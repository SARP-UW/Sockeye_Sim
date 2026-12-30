1. Start the server with `cargo run --manifest-path server/Cargo.toml`.
2. Run `python3 client.py` in the other terminal.

## Expected output

Server

```text
Listening on http://127.0.0.1:7878
```

Python client

```text
{'message': 'Hello, frontend!', 'backend': 'rust'}
```
