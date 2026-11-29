# Shared denoising model

DCAD, EM-DCAD, and TN-DCAD use the same Transformer encoder to predict activity logits from masked traces.

## Embeddings and Transformer encoder

```python
        self.token_embeddings = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.positional_encoding = PositionalEncoding(max_len=max_len, d_model=d_model)
        if self.use_noise_condition:
            self.mask_ratio_projection = nn.Linear(1, d_model)
        self.embedding_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(d_model, vocab_size)
```

## Learned position embeddings

```python
        self.position_embeddings = nn.Embedding(max_len, d_model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.size()
        device = input_ids.device
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, seq_len)
        return self.position_embeddings(position_ids)
```

## Mask-ratio conditioning and activity logits

```python
        token_embeddings = self.token_embeddings(input_ids)
        position_embeddings = self.positional_encoding(input_ids)

        embeddings = token_embeddings + position_embeddings
```

```python
            mask_ratio_embeddings = self.mask_ratio_projection(
                mask_ratios.float().unsqueeze(1)
            ).unsqueeze(1)
            embeddings = embeddings + mask_ratio_embeddings

        hidden_states = self.embedding_dropout(embeddings)

        src_key_padding_mask = attention_mask == 0
        hidden_states = self.encoder(src=hidden_states, src_key_padding_mask=src_key_padding_mask)
        return self.output_layer(hidden_states)
```
