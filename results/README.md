# results

JSON metrics and plots written by scripts. Do not edit by hand: the README tables are
generated from these files.

`rejector/<run>.json` compares the deployed model with v1, on banknotes and on photos without
Rupiah (from `rupiahvision.training.rejector`).

`stress/<run>.json` (from `rupiahvision.stress run`) is how often the deployed model names a
denomination for photos with no Rupiah in them.
