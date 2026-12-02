class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        unique_words = set()

        for sentence in texts:
            words = sentence.lower().split()

            for word in words:
                unique_words.add(word)

        sorted_words = sorted(unique_words)

        special_tokens = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token
        ]

        for idx, token in enumerate(special_tokens):
            self.word_to_id[token] = idx
            self.id_to_word[idx] = token

        idx = 4

        for word in sorted_words:
            self.word_to_id[word] = idx
            self.id_to_word[idx] = word
            idx += 1

        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        words = text.lower().split()
        token_ids = []

        for word in words:
            token_id = self.word_to_id.get(word, self.word_to_id[self.unk_token])
            token_ids.append(token_id)

        return token_ids

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        words = []

        for idx in ids:
            word = self.id_to_word.get(idx, self.unk_token)
            words.append(word)

        return " ".join(words)