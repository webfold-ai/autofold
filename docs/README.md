# Documentation index

- [`DELAYED_DEPENDENCIES.md`](DELAYED_DEPENDENCIES.md): what is deliberately not in this release yet, and why.
- [`hashtrinity/`](hashtrinity/): in-house design notes for the shared table primitive `autofold` and `boostfold`
  build on, moved from the `hashtrinity` repository of the same owner. The code now lives in
  `apeiron::map::hashtrinity` ([`webfold-ai/apeiron`](https://github.com/webfold-ai/apeiron)).
  - [`README.md`](hashtrinity/README.md): overview and API
  - [`FACES.md`](hashtrinity/FACES.md): the four merge faces (`set`/`count`/`link`/`keep`)
  - [`FOLDTRAIN_HANDOFF.md`](hashtrinity/FOLDTRAIN_HANDOFF.md): training-pipeline handoff notes
- [`internal/`](internal/): internal notes, not product documentation.

For the crate-level architecture (the guard → GBM → contract → artifact pipeline, why `AutoUnit::distill` refuses
rather than silently degrading, what the guard's coverage guarantee does and does not claim), see the top-level
[`README.md`](../README.md) and the module-level doc comments in [`autofold/src/`](../autofold/src/).

For this release's security posture, see [`../SECURITY.md`](../SECURITY.md) and [`../THREAT_MODEL.md`](../THREAT_MODEL.md).
