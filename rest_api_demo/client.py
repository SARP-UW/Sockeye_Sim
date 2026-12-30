import json
from urllib.parse import quote
from urllib.request import urlopen


def hello(name="frontend", base_url="http://127.0.0.1:7878"):
    url = f"{base_url}/hello?name={quote(name)}"

    with urlopen(url, timeout=5) as response:
        return json.load(response)


if __name__ == "__main__":
    print(hello())
