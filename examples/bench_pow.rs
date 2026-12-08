use std::time::Instant;

use randomx_rs::{RandomXCache, RandomXDataset, RandomXFlag, RandomXVM};

fn main() {
    let flags = RandomXFlag::get_recommended_flags();
    println!("flags {flags:?}");
    let seed = [7u8; 32];
    let full = std::env::args().nth(1).as_deref() == Some("full");
    let secs: f64 = 5.0;

    let cache = RandomXCache::new(flags, &seed).unwrap();
    let vm = if full {
        let t = Instant::now();
        let ds = RandomXDataset::new(flags, cache, 0).unwrap();
        println!("dataset init {:.1}s", t.elapsed().as_secs_f64());
        RandomXVM::new(flags | RandomXFlag::FLAG_FULL_MEM, None, Some(ds)).unwrap()
    } else {
        RandomXVM::new(flags, Some(cache), None).unwrap()
    };

    let mut buf = [0u8; 85];
    let mut n = 0u64;
    let t = Instant::now();
    while t.elapsed().as_secs_f64() < secs {
        buf[77..85].copy_from_slice(&n.to_le_bytes());
        vm.calculate_hash(&buf).unwrap();
        n += 1;
    }
    println!("single: {:.1} H/s", n as f64 / t.elapsed().as_secs_f64());

    for batch in [2usize, 4, 8] {
        let mut n = 0u64;
        let t = Instant::now();
        while t.elapsed().as_secs_f64() < secs {
            let inputs: Vec<[u8; 85]> = (0..batch)
                .map(|i| {
                    let mut b = [0u8; 85];
                    b[77..85].copy_from_slice(&(n + i as u64).to_le_bytes());
                    b
                })
                .collect();
            let refs: Vec<&[u8]> = inputs.iter().map(|b| b.as_slice()).collect();
            vm.calculate_hash_set(&refs).unwrap();
            n += batch as u64;
        }
        println!(
            "batch {batch}: {:.1} H/s",
            n as f64 / t.elapsed().as_secs_f64()
        );
    }
}
