//! Example target for hodgkin huxley demo.
mod common;
use oxidizemath::biology::neuroscience::HodgkinHuxleyNeuron;

fn main() {
    let io = common::ExampleIo::from_args();
    // Initialize a neuron at resting potential (-65.0 mV)
    let mut neuron = HodgkinHuxleyNeuron::new(-65.0);
    let dt = 0.01; // 0.01 ms time step

    // Simulate for 10ms with 10 uA/cm^2 current injection
    for _ in 0..1000 {
        neuron.update(dt, 10.0);
        if neuron.v() > 0.0 {
            println!("Action Potential Generated!");
            break;
        }
    }
    io.finish("hodgkin_huxley_demo", serde_json::json!({ "status": "ok" }));
}
