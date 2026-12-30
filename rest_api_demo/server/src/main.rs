use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

fn main() -> std::io::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:7878")?;
    println!("Listening on http://127.0.0.1:7878");

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => handle_request(stream)?,
            Err(error) => eprintln!("Connection error: {error}"),
        }
    }

    Ok(())
}

fn handle_request(mut stream: TcpStream) -> std::io::Result<()> {
    let mut buffer = [0; 4096];
    let bytes_read = stream.read(&mut buffer)?;
    let request = String::from_utf8_lossy(&buffer[..bytes_read]);
    let request_line = request.lines().next().unwrap_or_default();

    let response = if let Some(get) = request_line.strip_prefix("GET ") {
        let path = get.split(" HTTP/").next().unwrap_or_default();
        if path.starts_with("/hello") {
            let name = path.split_once("?name=").map(|(_, value)| value);
            let name = name.filter(|s| !s.is_empty()).unwrap_or("frontend");
            let body = format!("{{\"message\":\"Hello, {name}!\",\"backend\":\"rust\"}}");
            http_response("200 OK", &body)
        } else {
            http_response("404 Not Found", "{\"error\":\"route not found\"}")
        }
    } else {
        http_response("405 Method Not Allowed", "{\"error\":\"GET required\"}")
    };

    stream.write_all(response.as_bytes())
}

fn http_response(status: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}
