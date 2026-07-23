-- The hashtrinity proof corpus: the dependency cone that grounds the crate's guarantees.
-- See THEOREMS.md for the theorem → API map.
import HashTrinity.RadixDescent      -- fold injectivity, chain separation, load/collision bounds
import HashTrinity.FoldDepth         -- why one fold is lossy; the golden-128 / synthesis fold
import HashTrinity.GroupProbe        -- the SIMD group probe: winnow-exact, dichotomy, tag width
import HashTrinity.Core              -- the four merges are the only container freedom
import HashTrinity.Song.Table        -- the `run` guards: sequential put-with-merge (Mathlib-free)
