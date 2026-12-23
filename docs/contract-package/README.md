# Contract package notes

Notes kept while building `seldon-modular-model` (`packages/seldon-modular-model/`) as a team outside the SELDON service, for the seldon-service team and for whoever builds the next release.

## Friction logs

There is one log per SELDON model contract version the package was moved to. A log is not edited once its release ships, so both teams can cite its entries. Entry numbers continue across logs, so a number names one entry.

| Log | Contract | Package release | seldon-service commit | Entries |
|---|---|---|---|---|
| [friction-log.md](friction-log.md) | 1.0 | 1.0.0 | `d1544a67808a3d231e96a1f2f809f799569600e8` | 1-12 |
| [friction-log-contract-1.1.md](friction-log-contract-1.1.md) | 1.1 | 1.1.0 | `5da0d419def5f98d7b8b657ae2c85e578337d1e0` | 13-17, and the status of 1-12 |

The next contract version gets a new file, `friction-log-contract-<version>.md`, opening with the status of every entry still open.

## Other notes

- [regenerating-reference-outputs.md](regenerating-reference-outputs.md): how to re-record the package's reference outputs when its numerics change.
