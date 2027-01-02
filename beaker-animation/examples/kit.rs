fn main() -> anyhow::Result<()> {
    beaker_animation::kit::make(&std::env::args().skip(1).collect::<Vec<_>>())
}
