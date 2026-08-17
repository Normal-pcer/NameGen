import torch
import torch.nn as nn

BOS, EOS = "<BOS>", "<EOS>"
GENDER_ID = {"男": 0, "女": 1}
GENDER_NAME = {0: "男", 1: "女"}
GENDER_ALIASES = {
    "男": "男",
    "male": "男",
    "m": "男",
    "女": "女",
    "female": "女",
    "f": "女",
}


def normalize_gender(gender):
    try:
        return GENDER_ALIASES[gender.lower()]
    except (KeyError, AttributeError):
        raise ValueError(
            f"gender 必须是 {list(GENDER_ID)} 之一（支持 male/female/m/f 别名）"
        )


class NameModel(nn.Module):
    def __init__(self, vocab_size, embed=128, hidden=128, n_genders=2):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, embed, padding_idx=0)
        self.gender_emb = nn.Embedding(n_genders, embed)
        self.gru = nn.GRU(embed * 2, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)
        self.out.weight = self.char_emb.weight

    def forward(self, x, g, lengths=None):
        e = torch.cat(
            [self.char_emb(x), self.gender_emb(g).unsqueeze(1).expand(-1, x.size(1), -1)],
            dim=-1,
        )
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                e, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            h, _ = self.gru(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        else:
            h, _ = self.gru(e)
        return self.out(h)

    def step(self, x, g, h):
        e = torch.cat(
            [self.char_emb(x), self.gender_emb(g).unsqueeze(1).expand(-1, x.size(1), -1)],
            dim=-1,
        )
        h, _ = self.gru(e, h)
        return self.out(h[:, -1]), h