import marimo

__generated_with = "0.19.11"
app = marimo.App()


@app.cell
def _(mo):
    mo.md(r"""
    # Architectures

    ## RNN

    ![RNN](https://cdn.analyticsvidhya.com/wp-content/uploads/2024/09/image-80.webp)

    *Src: analyticsvidhya.com*
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    # Load Modules
    """)
    return


@app.cell
def _():
    from icecream import ic
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        BertTokenizer,
        BertForSequenceClassification,
    )
    import polars as pl
    from sklearn.model_selection import train_test_split

    ic(torch.__version__)
    # Check if CUDA (GPU support) is available
    ic(torch.cuda.is_available())
    # Get name of the GPU
    if torch.cuda.is_available():
        ic(torch.cuda.get_device_name(0))
    return (
        BertForSequenceClassification,
        BertTokenizer,
        DataLoader,
        TensorDataset,
        ic,
        nn,
        optim,
        pl,
        torch,
        train_test_split,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## Load Data
    """)
    return


@app.cell
def _(ic, pl):
    train_df = pl.scan_csv(
        "../data/yelp_review_polarity_csv/train.csv",
        has_header=False,
        new_columns=["Rating", "Review"],
        schema_overrides=[pl.Int8, pl.String],
    ).with_columns(
        pl.when(pl.col("Rating") > 2).then(1).otherwise(0).cast(pl.Int8).alias("Polarity")
    )
    ic(train_df.head().collect())
    test_df = pl.scan_csv(
        "../data/yelp_review_polarity_csv/test.csv",
        has_header=False,
        new_columns=["Rating", "Review"],
        schema_overrides=[pl.Int8, pl.String],
    ).with_columns(
        pl.when(pl.col("Rating") > 2).then(1).otherwise(0).cast(pl.Int8).alias("Polarity")
    )
    ic(test_df.head().collect());
    return (train_df,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Train-Validation Split
    """)
    return


@app.cell
def _(ic, pl, train_df, train_test_split):
    N = 10_000  # Small dataset for dev
    X, y = (
        train_df.select(pl.col("Review")).head(N).collect().to_series().to_list(),
        train_df.select(pl.col("Polarity")).head(N).collect().to_series().to_list(),
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    ic(len(X_train))
    ic(len(y_val));
    return X_train, X_val, y_train, y_val


@app.cell
def _(mo):
    mo.md(r"""
    ## Tokenizer
    """)
    return


@app.cell
def _(BertTokenizer, X_train, X_val, ic):
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    VOCAB_SIZE = tokenizer.vocab_size


    def tokenize(texts):
        return tokenizer(
            texts,
            max_length=200,  # TODO: Could this cause too much truncation?
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )


    X_train_padded = tokenize(X_train)["input_ids"]
    X_val_padded = tokenize(X_val)["input_ids"]
    ic(VOCAB_SIZE);
    return VOCAB_SIZE, X_train_padded, X_val_padded


@app.cell
def _(mo):
    mo.md(r"""
    ## Prepare DataLoader
    """)
    return


@app.cell
def _():
    BATCH_SIZE = 32
    return (BATCH_SIZE,)


@app.cell
def _(BATCH_SIZE, DataLoader, TensorDataset, X_train_padded, y_train):
    dataset = TensorDataset(X_train_padded, y_train)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    return (dataloader,)


@app.cell
def _(mo):
    mo.md(r"""
    ## `train` Function
    """)
    return


@app.function
def train(model, optimizer, criterion, dataloader, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in dataloader:
            optimizer.zero_grad()
            preds = model(X_batch).squeeze(1)
            loss = criterion(preds, y_batch.float())
            loss.backward()
            optimizer.step()

            # Accuracy
            total_loss += loss.item()
            predicted = (preds >= 0.5).float()  # threshold at 0.5
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        print(
            f"Epoch {epoch + 1}/{epochs} — Loss: {avg_loss:.4f} | Accuracy: {accuracy:.4f}"
        )


@app.cell
def _(mo):
    mo.md(r"""
    ## RNN
    """)
    return


@app.cell
def _(VOCAB_SIZE, ic, nn, torch):
    class RNNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(VOCAB_SIZE, 64)
            self.rnn = nn.RNN(64, 64, batch_first=True)
            self.fc = nn.Linear(64, 1)

        def forward(self, x):
            x = self.embedding(x)  # (batch, seq_len) -> (batch, seq_len, 64)
            _, hidden = self.rnn(x)  # hidden: (1, batch, 64)
            x = hidden.squeeze(0)  # (batch, 64) — equivalent to return_sequences=False
            x = torch.sigmoid(self.fc(x))  # (batch, 1)
            return x


    rnn_model = RNNModel()
    ic(rnn_model);
    return (rnn_model,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Loss and Optimizer Choice
    """)
    return


@app.cell
def _(dataloader, nn, optim, rnn_model):
    rnn_criterion = nn.BCELoss()
    rnn_optimizer = optim.Adam(rnn_model.parameters())

    train(rnn_model, rnn_optimizer, rnn_criterion, dataloader, epochs=2)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## LSTM
    """)
    return


@app.cell
def _(VOCAB_SIZE, nn, torch):
    class LSTMModel(nn.Module):
        def __init__(self, vocab_size=VOCAB_SIZE, embedding_dim=64, hidden_dim=64):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
            self.fc = nn.Linear(hidden_dim, 1)

        def forward(self, x):
            x = self.embedding(x)  # (batch, seq_len) -> (batch, seq_len, 64)
            _, (hidden, cell) = self.lstm(x)  # hidden: (1, batch, 64), cell: (1, batch, 64)
            x = hidden.squeeze(0)  # (batch, 64)
            x = torch.sigmoid(self.fc(x))  # (batch, 1)
            return x

    return (LSTMModel,)


@app.cell
def _(LSTMModel, VOCAB_SIZE, dataloader, nn, optim):
    lstm_model = LSTMModel(vocab_size=VOCAB_SIZE)
    lstm_optimizer = optim.Adam(lstm_model.parameters())
    lstm_criterion = nn.BCELoss()

    train(lstm_model, lstm_optimizer, lstm_criterion, dataloader, epochs=2)
    return (lstm_model,)


@app.cell
def _(mo):
    mo.md(r"""
    ## BERT
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Tokenize
    """)
    return


@app.cell
def _(BertTokenizer, X_train, X_val):
    bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    # Tokenize your texts
    X_train_encodings = bert_tokenizer(
        X_train,  # list of strings
        padding=True,
        truncation=True,
        max_length=200,
        return_tensors=None,  # returns lists, not tensors
    )

    X_val_encodings = bert_tokenizer(
        X_val,
        padding=True,
        truncation=True,
        max_length=200,
        return_tensors=None,
    )
    return X_train_encodings, X_val_encodings


@app.cell
def _(BertForSequenceClassification, ic, optim, torch):
    # Step 3: Initialize model
    bert_model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=2,  # binary classification
    )

    # Step 4: Setup training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bert_model.to(device)

    bert_optimizer = optim.Adam(bert_model.parameters())

    ic(device);
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Dataloader
    """)
    return


@app.cell
def _(
    BATCH_SIZE,
    DataLoader,
    TensorDataset,
    X_train_encodings,
    X_val_encodings,
    torch,
    y_train,
    y_val,
):
    X_train_bert = TensorDataset(
        X_train_encodings["input_ids"],
        X_train_encodings["attention_mask"],
        torch.tensor(y_train),
    )

    X_val_bert = TensorDataset(
        X_val_encodings["input_ids"],
        X_val_encodings["attention_mask"],
        torch.tensor(y_val),
    )

    train_dataloader_bert = DataLoader(X_train_bert, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader_bert = DataLoader(X_val_bert, batch_size=BATCH_SIZE)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Evaluation
    """)
    return


@app.cell
def _(X_val_padded, ic, lstm_model, rnn_model, torch, y_val):
    from sklearn.metrics import accuracy_score, classification_report


    def evaluate(model, X, y):
        model.eval()  # disables dropout/batchnorm during inference
        with torch.no_grad():  # disables gradient calculation
            preds = model(X).squeeze(1)
            preds = (preds > 0.5).int().numpy()

        ic("RNN Accuracy:", accuracy_score(y, preds))
        ic(classification_report(y, preds))


    evaluate(rnn_model, X_val_padded, y_val)
    evaluate(lstm_model, X_val_padded, y_val)
    return


if __name__ == "__main__":
    app.run()
