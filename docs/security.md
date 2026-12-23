# Security

This is a demo for one laptop, not a production system.

- **Only this computer can connect.** Every open port is bound to 127.0.0.1, and Prometheus has none.
  That is why the API has no login, and Kafka and Redis no password. Add both, and encryption, before
  exposing any of it. Docker before version 28 did not enforce this against computers in the same network.
- **Websites learn nothing.** A page in your browser can send requests to your own computer. The API and
  Grafana do not let it read the answers. They also answer to a few fixed names only, such as `localhost`,
  so no website can pass for one of them. The databases refuse whatever a browser sends.
- **The control room only reads.** It runs no script but its own, no other website can show it inside a frame, and texts
  written by an AI are shown as plain text. It names no cards and no single purchases.
- **Programs on this computer are trusted.** A single damaged, extreme or oversized message stops nothing.
  But whoever can write to Kafka could send false purchases and labels, delete the topics, or stop the
  worker with data that is made for just that, for example many oversized messages at once.
- **Grafana has no accounts.** Visitors can look but not change anything. The dashboard comes from
  a file in this repository.
- **The containers have few rights.** With Compose, all of them run as normal users and cannot get more
  rights, and all but Redpanda have a read-only file system. With Kubernetes there is one exception: the
  node is a privileged container.
- **Only load models you trained yourself.** Model files are read with joblib, which can run code
  hidden inside a file. The platform keeps them in PostgreSQL, so whoever can write to the database
  can run code in the worker and the API. It would end with the data: the file with which a new platform
  starts is always made from MLflow, never from the database.
- **Every Python package in the image has a fixed version**, so a new build cannot bring in others.
- **Nobody is told how you use it.** MLflow, Redpanda and Grafana would send usage data to their makers.
  That is switched off here. Only the page <http://localhost:8000/docs> loads a script from the internet.
- **Card numbers are stored as they are.** That is fine only because they are simulated. Real ones
  would have to be replaced with tokens.
- **All programs share one database user**, which may do everything. Its password is in this repository, so separate users
  would protect nothing here. A real system needs both: a secret for each program, and only the rights it uses.
- **GitHub Actions** are pinned to exact commits and can only read the repository.
