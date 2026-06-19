class AttnLabelConverter(object):
    def __init__(self, character):
        # character set
        list_token = ['[GO]', '[s]']
        self.character = list_token + list(character)

        self.dict = {char: i for i, char in enumerate(self.character)}

    def encode(self, texts, max_length=25):
        batch_size = len(texts)
        lengths = [len(t) + 1 for t in texts]  # +1 for [s]

        batch_text = [[0] * (max_length + 1) for _ in range(batch_size)]

        for i, text in enumerate(texts):
            text = list(text) + ['[s]']
            for j, char in enumerate(text):
                batch_text[i][j] = self.dict.get(char, 0)

        return batch_text, lengths

    def decode(self, preds_index):
        texts = []
        for idx_seq in preds_index:
            char_list = []
            for idx in idx_seq:
                if idx < len(self.character):
                    char_list.append(self.character[idx])
            text = ''.join(char_list)
            text = text.replace('[GO]', '').replace('[s]', '')
            texts.append(text)
        return texts
    