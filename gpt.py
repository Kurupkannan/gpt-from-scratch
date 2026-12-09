import torch
import torch.nn as nn
from torch.nn import functional as F

# Model and training settings
batch_size = 64
context_length = 256
training_steps = 5000
evaluation_interval = 500
learning_rate = 3e-4
compute_device = '`cuda`' if torch.cuda.is_available() else 'cpu'
evaluation_batches = 200
embedding_dimension = 384
attention_heads = 6
transformer_layers = 6
dropout_rate = 0.2

torch.manual_seed(1337)

with open('input.txt', 'r', encoding='utf-8') as input_file:
    source_text = input_file.read()

# Build a character-level vocabulary and its conversion tables.
vocabulary_characters = sorted(set(source_text))
vocabulary_size = len(vocabulary_characters)
character_to_id = {character: index for index, character in enumerate(vocabulary_characters)}
id_to_character = {index: character for index, character in enumerate(vocabulary_characters)}


def encode_text(text_to_encode):
    return [character_to_id[character] for character in text_to_encode]


def decode_tokens(token_ids):
    return ''.join(id_to_character[token_id] for token_id in token_ids)


# Split the encoded text into training and validation portions.
token_data = torch.tensor(encode_text(source_text), dtype=torch.long)
training_data_length = int(0.9 * len(token_data))
training_data = token_data[:training_data_length]
validation_data = token_data[training_data_length:]


def get_batch(data_split):
    """Return a batch of input sequences and their next-character targets."""
    split_data = training_data if data_split == 'train' else validation_data
    starting_positions = torch.randint(len(split_data) - context_length, (batch_size,))
    input_sequences = torch.stack([
        split_data[position:position + context_length]
        for position in starting_positions
    ])
    target_sequences = torch.stack([
        split_data[position + 1:position + context_length + 1]
        for position in starting_positions
    ])
    return input_sequences.to(compute_device), target_sequences.to(compute_device)


@torch.no_grad()
def estimate_loss():
    average_losses = {}
    language_model.eval()
    for data_split in ('train', 'val'):
        batch_losses = torch.zeros(evaluation_batches)
        for batch_index in range(evaluation_batches):
            input_sequences, target_sequences = get_batch(data_split)
            _, batch_loss = language_model(input_sequences, target_sequences)
            batch_losses[batch_index] = batch_loss.item()
        average_losses[data_split] = batch_losses.mean()
    language_model.train()
    return average_losses


class AttentionHead(nn.Module):
    """One masked self-attention head."""

    def __init__(self, head_dimension):
        super().__init__()
        self.key_projection = nn.Linear(embedding_dimension, head_dimension, bias=False)
        self.query_projection = nn.Linear(embedding_dimension, head_dimension, bias=False)
        self.value_projection = nn.Linear(embedding_dimension, head_dimension, bias=False)
        self.register_buffer(
            'causal_mask', torch.tril(torch.ones(context_length, context_length))
        )
        self.attention_dropout = nn.Dropout(dropout_rate)

    def forward(self, input_states):
        batch_count, sequence_length, _ = input_states.shape
        key_states = self.key_projection(input_states)
        query_states = self.query_projection(input_states)
        attention_scores = query_states @ key_states.transpose(-2, -1)
        attention_scores = attention_scores * key_states.shape[-1] ** -0.5
        attention_scores = attention_scores.masked_fill(
            self.causal_mask[:sequence_length, :sequence_length] == 0,
            float('-inf'),
        )
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)
        value_states = self.value_projection(input_states)
        return attention_weights @ value_states


class MultiHeadAttention(nn.Module):
    """Run several self-attention heads in parallel."""

    def __init__(self, head_count, head_dimension):
        super().__init__()
        self.attention_heads = nn.ModuleList([
            AttentionHead(head_dimension) for _ in range(head_count)
        ])
        self.output_projection = nn.Linear(head_dimension * head_count, embedding_dimension)
        self.output_dropout = nn.Dropout(dropout_rate)

    def forward(self, input_states):
        combined_heads = torch.cat(
            [attention_head(input_states) for attention_head in self.attention_heads],
            dim=-1,
        )
        return self.output_dropout(self.output_projection(combined_heads))


class FeedForward(nn.Module):
    """Apply a position-wise feed-forward network."""

    def __init__(self, input_dimension):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dimension, 4 * input_dimension),
            nn.ReLU(),
            nn.Linear(4 * input_dimension, input_dimension),
            nn.Dropout(dropout_rate),
        )

    def forward(self, input_states):
        return self.network(input_states)


class TransformerBlock(nn.Module):
    """A transformer block with attention and feed-forward residual paths."""

    def __init__(self, model_dimension, head_count):
        super().__init__()
        head_dimension = model_dimension // head_count
        self.self_attention = MultiHeadAttention(head_count, head_dimension)
        self.feed_forward = FeedForward(model_dimension)
        self.attention_layer_norm = nn.LayerNorm(model_dimension)
        self.feed_forward_layer_norm = nn.LayerNorm(model_dimension)

    def forward(self, input_states):
        input_states = input_states + self.self_attention(
            self.attention_layer_norm(input_states)
        )
        input_states = input_states + self.feed_forward(
            self.feed_forward_layer_norm(input_states)
        )
        return input_states


class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embeddings = nn.Embedding(vocabulary_size, embedding_dimension)
        self.position_embeddings = nn.Embedding(context_length, embedding_dimension)
        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(embedding_dimension, head_count=attention_heads)
            for _ in range(transformer_layers)
        ])
        self.final_layer_norm = nn.LayerNorm(embedding_dimension)
        self.language_model_head = nn.Linear(embedding_dimension, vocabulary_size)
        self.apply(self._initialize_weights)

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, target_ids=None):
        _, sequence_length = token_ids.shape
        token_embeddings = self.token_embeddings(token_ids)
        position_ids = torch.arange(sequence_length, device=compute_device)
        position_embeddings = self.position_embeddings(position_ids)
        hidden_states = token_embeddings + position_embeddings
        hidden_states = self.transformer_blocks(hidden_states)
        hidden_states = self.final_layer_norm(hidden_states)
        token_logits = self.language_model_head(hidden_states)

        if target_ids is None:
            loss = None
        else:
            batch_count, sequence_length, vocabulary_count = token_logits.shape
            token_logits = token_logits.view(batch_count * sequence_length, vocabulary_count)
            target_ids = target_ids.view(batch_count * sequence_length)
            loss = F.cross_entropy(token_logits, target_ids)

        return token_logits, loss

    def generate(self, token_ids, tokens_to_generate):
        for _ in range(tokens_to_generate):
            context_token_ids = token_ids[:, -context_length:]
            token_logits, _ = self(context_token_ids)
            next_token_logits = token_logits[:, -1, :]
            next_token_probabilities = F.softmax(next_token_logits, dim=-1)
            sampled_next_token = torch.multinomial(next_token_probabilities, num_samples=1)
            token_ids = torch.cat((token_ids, sampled_next_token), dim=1)
        return token_ids


language_model = GPTLanguageModel().to(compute_device)
parameter_count_millions = sum(
    parameter.numel() for parameter in language_model.parameters()
) / 1e6
print(parameter_count_millions, 'M parameters')

optimizer = torch.optim.AdamW(language_model.parameters(), lr=learning_rate)

for training_step in range(training_steps):
    if training_step % evaluation_interval == 0 or training_step == training_steps - 1:
        split_losses = estimate_loss()
        print(
            f"step {training_step}: train loss {split_losses['train']:.4f}, "
            f"val loss {split_losses['val']:.4f}"
        )

    input_batch, target_batch = get_batch('train')
    _, training_loss = language_model(input_batch, target_batch)
    optimizer.zero_grad(set_to_none=True)
    training_loss.backward()
    optimizer.step()

generation_context = torch.zeros((1, 1), dtype=torch.long, device=compute_device)
generated_token_ids = language_model.generate(generation_context, tokens_to_generate=500)
print(decode_tokens(generated_token_ids[0].tolist()))
