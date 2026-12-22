# Experiments repo

A collection of independent experiments, not one application.

- Start new work with `./scripts/new <name>`; don't create experiment folders by hand.
- Keep each experiment self-contained in its folder: code, dependency manifest and
  lockfile. Never import from another experiment; copy the code instead.
- Work only in the experiment at hand; leave the others unchanged.
- Keep the experiment's README current: how to run it, what was found, and the
  `Status:` line (`active`, `done` or `abandoned`), which `./scripts/list` reads.
- Record negative results too.
- Never commit secrets, or large data and model files. Secrets go in `.env`
  (ignored), with the variable names in `.env.example`. Data goes in the
  experiment's `data/` (ignored); say in its README how to get it.
