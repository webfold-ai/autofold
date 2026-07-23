//! Does multishot recv close the residual small-chunk gap the io_uring DBMS paper (arXiv
//! 2512.04859) named as the fix — certify a connection's recv ONCE (`register_recv_ring` +
//! `submit_recv_multishot`) instead of once per operation (`submit_read`)? Real TCP loopback,
//! `CONNS` connections moving a fixed `TOTAL` bytes, swept across the same chunk sizes
//! (512B/4096B/65536B) that located the original gap in tokio-xor (ptyktos/drafts/hashtrinity.md).
//!
//! cargo run --release --example recv_multishot_bench --features reactor-iouring

use hashtrinity::reactor::{Driver, Events, IoUringDriver, Token};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsFd;
use std::thread;
use std::time::Instant;

const CONNS: usize = 32;
const TOTAL: usize = 32 * 1024 * 1024;
const RECV_BUF: u32 = 65536;
const RING_ENTRIES: u16 = 8;

fn spawn_writers(addr: std::net::SocketAddr, per_conn: usize, chunk: usize) {
    for _ in 0..CONNS {
        thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_nodelay(true).unwrap(); // Nagle+delayed-ACK is a TCP-stack confound, not the
            // io_uring submission mechanism under test — rule it out on both ends.
            let data = vec![0xABu8; chunk];
            let mut sent = 0usize;
            while sent < per_conn {
                let n = (per_conn - sent).min(chunk);
                s.write_all(&data[..n]).unwrap();
                sent += n;
            }
        });
    }
}

fn accept_conns(listener: &TcpListener) -> Vec<TcpStream> {
    (0..CONNS)
        .map(|_| {
            let s = listener.accept().unwrap().0;
            s.set_nodelay(true).unwrap();
            s
        })
        .collect()
}

/// The current best one-shot path: submit a fresh `submit_read` per operation, all `CONNS`
/// not-yet-inflight reads batched into the SAME `wait()` call — the streaming law already
/// applied at the submission level, same shape hashtrinity's own
/// `io_uring_many_reads_and_writes_batch_through_one_wait` test proves.
fn bench_one_shot(chunk: usize) -> f64 {
    let per_conn = TOTAL / CONNS;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_writers(addr, per_conn, chunk);
    let conns = accept_conns(&listener);

    let mut driver = IoUringDriver::new(128).unwrap();
    let mut received = vec![0usize; CONNS];
    let mut inflight = vec![false; CONNS];

    let t0 = Instant::now();
    let mut total_received = 0usize;
    let mut wait_calls = 0u64;
    let mut completions_reaped = 0u64;
    while total_received < per_conn * CONNS {
        for i in 0..CONNS {
            if received[i] < per_conn && !inflight[i] {
                driver.submit_read(Token(i), conns[i].as_fd(), vec![0u8; chunk]);
                inflight[i] = true;
            }
        }
        let mut events = Events::new();
        driver.wait(&mut events, None).unwrap();
        wait_calls += 1;
        for (token, r) in events.iter() {
            if r.is_done() {
                completions_reaped += 1;
                let res = events.result(token).unwrap();
                driver.take_buffer(token);
                inflight[token.0] = false;
                if res > 0 {
                    received[token.0] += res as usize;
                    total_received += res as usize;
                }
            }
        }
    }
    eprintln!(
        "  [one-shot diag chunk={chunk}] wait_calls={wait_calls} enter_calls={} completions={completions_reaped}",
        driver.enter_calls()
    );
    t0.elapsed().as_secs_f64()
}

/// The multishot path: certify each connection's recv pool and arm ONCE, then drain whatever
/// arrived on each `wait()` — no resubmission unless `Readiness::ENDED` fires.
fn bench_multishot(chunk: usize) -> f64 {
    let per_conn = TOTAL / CONNS;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    spawn_writers(addr, per_conn, chunk);
    let conns = accept_conns(&listener);

    let mut driver = IoUringDriver::new(128).unwrap();
    for i in 0..CONNS {
        driver.register_recv_ring(i as u16, RING_ENTRIES, RECV_BUF).unwrap();
    }
    let mut received = vec![0usize; CONNS];

    let t0 = Instant::now();
    for i in 0..CONNS {
        driver.submit_recv_multishot(Token(i), conns[i].as_fd(), i as u16).unwrap();
    }
    let mut total_received = 0usize;
    let mut wait_calls = 0u64;
    let mut rearms = 0u64;
    let mut completions_reaped = 0u64;
    while total_received < per_conn * CONNS {
        let mut events = Events::new();
        driver.wait(&mut events, None).unwrap();
        wait_calls += 1;
        for (token, r) in events.iter() {
            while let Some((res, _buf, _sock_nonempty)) = driver.recv_multishot_take(token) {
                completions_reaped += 1;
                if res > 0 {
                    received[token.0] += res as usize;
                    total_received += res as usize;
                }
            }
            if r.is_ended() && received[token.0] < per_conn {
                rearms += 1;
                driver.submit_recv_multishot(token, conns[token.0].as_fd(), token.0 as u16).unwrap();
            }
        }
    }
    eprintln!(
        "  [multishot diag chunk={chunk}] wait_calls={wait_calls} enter_calls={} rearms={rearms} completions={completions_reaped}",
        driver.enter_calls()
    );
    t0.elapsed().as_secs_f64()
}

fn main() {
    println!("{TOTAL} bytes / {CONNS} conns, real TCP loopback");
    println!("{:<10} {:>14} {:>14} {:>9}", "chunk", "one-shot(s)", "multishot(s)", "speedup");
    for &chunk in &[512usize, 4096, 65536] {
        let a = bench_one_shot(chunk);
        let b = bench_multishot(chunk);
        println!("{:<10} {:>14.4} {:>14.4} {:>8.2}x", chunk, a, b, a / b);
    }
}
