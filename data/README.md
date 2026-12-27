# Tiny Shakespeare

The included zlib stream expands to the 1,115,394-byte, 65-character
[char-rnn input](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).
SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
The text comes from Shakespeare. The [source project](https://github.com/karpathy/char-rnn#license)
identifies its license as MIT. Credit to Andrej Karpathy for the dataset distribution.
See [the license](LICENSE) for the source project's notice and terms.

The first 90% of characters supply training windows. The next 5% are reserved for development and
the last 5% for validation. Windows for evaluation begin at the partition boundary. No external
tokenizer, download, archive extraction or network service is needed.
