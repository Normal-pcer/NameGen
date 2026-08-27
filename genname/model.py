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


class PinyinNameModel(nn.Module):
    """内化读音的拼音模型：输入仅 (字, 性别)，推理 table-free。
    - 拼音通道(channel dropout) + 辅助头在训练期把读音教进权重；
    - pos_emb 编码『已输入的名用字个数』，让模型学到 gp=2 之后应停(EOS)；
    - 推理时 px/pt/pd 全 0，仅喂字与 gp。
    """

    def __init__(self, vocab_size, n_syl, n_tone, embed=128, syl_embed=64,
                 tone_embed=16, hidden=128, n_genders=2, pos_dim=24, pos_max=5,
                 channel_dropout=0.0):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, embed, padding_idx=0)
        self.syl_emb = nn.Embedding(n_syl, syl_embed, padding_idx=0)
        self.tone_emb = nn.Embedding(n_tone, tone_embed, padding_idx=0)
        self.gender_emb = nn.Embedding(n_genders, embed)
        self.pos_emb = nn.Embedding(pos_max + 1, pos_dim, padding_idx=0)
        self.gru = nn.GRU(embed + syl_embed + tone_embed + embed + pos_dim,
                          hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)
        self.out.weight = self.char_emb.weight
        self.syl_out = nn.Linear(hidden, n_syl)
        self.tone_out = nn.Linear(hidden, n_tone)
        self.channel_dropout = channel_dropout

    def _embed(self, x, px, pt, pd, g, gp):
        ce = self.char_emb(x)
        if self.training and self.channel_dropout > 0:
            drop = (torch.rand_like(pd) < self.channel_dropout).float()
            pd = pd * (1.0 - drop)
            px = (px * (1.0 - drop)).long()
            pt = (pt * (1.0 - drop)).long()
        pd_e = pd.unsqueeze(-1)
        se = self.syl_emb(px) * pd_e
        te = self.tone_emb(pt) * pd_e
        ge = self.gender_emb(g).unsqueeze(1).expand(-1, x.size(1), -1)
        pe = self.pos_emb(gp)
        return torch.cat([ce, se, te, ge, pe], dim=-1)

    def forward(self, x, g, px, pt, pd, lengths, gp):
        e = self._embed(x, px, pt, pd, g, gp)
        packed = nn.utils.rnn.pack_padded_sequence(
            e, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        return self.out(h), self.syl_out(h), self.tone_out(h)

    def step(self, x, g, px, pt, pd, gp, h):
        e = self._embed(x, px, pt, pd, g, gp)
        h, _ = self.gru(e, h)
        return self.out(h[:, -1]), self.syl_out(h[:, -1]), self.tone_out(h[:, -1]), h
