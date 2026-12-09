#![doc = include_str!("../README.md")]

use oxidizemath::prelude::TheoryDescribable;

fn main() {
    let tier = oxidizemath::fit::FitModel::Linear.maturity_tier();
    println!(
        "oxidizemath central benchmarks v{} (fit kernel tier: {tier:?})\n\
         Targets:\n\
           - engines_criterion (all 6 Tier 2 engines)\n\
           - domains_criterion (all 13 Tier 3 domains)\n\
           - solvers_callgrind (Linux iai-callgrind instruction gates)\n\
         Run via: cargo bench -p benchmarks --bench <target>",
        env!("CARGO_PKG_VERSION")
    );
}
