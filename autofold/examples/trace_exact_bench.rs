use autofold::trace::{Trace, Determinism};
use std::{hint::black_box,time::Instant};
fn main(){
 for n in [128usize,1024,8192]{
   let mut trace=Trace::new();
   for i in 0..n{trace.record("fact","colour",format!("Document {i:06}"),"blue");}
   trace.record("fact","colour","Document 000000","blue");
   trace.record("fact","colour",format!("Document {:06}",n-1),"green");
   let queries=[("agreement","Document 000000".to_string()),("conflict",format!("Document {:06}",n-1)),("absent",format!("Absent {n:06}"))];
   for (name,key) in queries{
     let expected=match name{"agreement"=>Determinism::Deterministic,"conflict"=>Determinism::Divergent{distinct_outputs:2},_=>Determinism::Unwitnessed};
     assert_eq!(trace.determinism_of("fact","colour",&key),expected);
     let t=Instant::now();
     black_box(trace.determinism_of("fact","colour",&key));
     let first_ns=t.elapsed().as_nanos();
     let repeat=(2_000_000/n).max(1);let mut times=Vec::new();
     for _ in 0..7{let t=Instant::now();for _ in 0..repeat{black_box(trace.determinism_of("fact","colour",black_box(&key)));}times.push(t.elapsed().as_secs_f64()*1e9/repeat as f64);}
     times.sort_by(f64::total_cmp);
     println!("rows={} kind={} first_ns={} median_ns={:.1} queries_per_sec={:.1}",n+2,name,first_ns,times[3],1e9/times[3]);
   }
 }
}

