# Named Entity Recognition (NER) Technical Documentation

---

# 1. Project Overview

Named Entity Recognition (NER) is a fundamental task in Natural Language Processing (NLP) categorized under information extraction. The primary objective of NER is to locate and classify named entities in unstructured text into pre-defined categories. These categories typically include names of persons (`PER`), organizations (`ORG`), geographic locations (`LOC`), and miscellaneous entities (`MISC`) that do not fall into the other three groups (such as nationalities, products, or artistic works).

This specific project is an end-to-end NLP system designed to perform high-performance NER. It leverages a modern, lightweight Transformer architecture, fine-tunes it on a standard benchmark dataset, and deploys it via an interactive interface. The project is structured into two main operational phases:

1. **Phase 1: Training Phase (Jupyter Notebook):** Detailed in [NER_Complete_Project.ipynb](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/NER_Complete_Project.ipynb). This phase is responsible for:
   * Setting up the Python development environment and downloading necessary dependencies.
   * Loading and analyzing the standard `conll2003` dataset.
   * Tokenizing the input sentences using sub-word units and aligning the entity labels with the newly generated sub-word tokens.
   * Loading the pre-trained `distilbert-base-cased` model weights and configuring the token classification head.
   * Fine-tuning the model using the Hugging Face `Trainer` API with tailored hyperparameters.
   * Evaluating the model's accuracy, precision, recall, and $F_1$-score on validation and test sets.
   * Exporting the final model weights and tokenizer configurations to a local directory.

2. **Phase 2: Inference/Running Phase (Python Script):** Detailed in [running the model.py](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/running%20the%20model.py). This phase is responsible for:
   * Loading the pre-trained weights and tokenizer configuration from the local storage folder [my_local_ner_model](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/my_local_ner_model).
   * Building an NLP pipeline dedicated to token classification with entity aggregation.
   * Formatting raw text outputs to extract and label entities.
   * Spinning up a local web-based graphical user interface (GUI) using Gradio to allow users to input text interactively and visualize predicted entities with dynamic highlights.

---

# 2. Setup and Dependencies

To run the training notebook and execution script, several key Python packages must be installed. The environment installation command executed in the training notebook is:

```bash
pip install -q transformers datasets evaluate seqeval gradio accelerate
```

### Explanations of Core Libraries

* **`transformers` (Hugging Face):** This library provides access to state-of-the-art pre-trained models, tokenizers, and training utilities. It is used to load the pre-trained `distilbert-base-cased` model, instantiate the tokenizer, and orchestrate the training loop via the `Trainer` class.
* **`datasets` (Hugging Face):** A lightweight library to download and run public datasets. It is used to download and split the `conll2003` dataset.
* **`torch` (PyTorch):** The primary machine learning and deep learning backend framework. It is used to manage tensor operations, represent model weights, compute loss gradients, and accelerate training on GPU hardware (via CUDA).
* **`seqeval`:** A specialized evaluation framework designed specifically for sequence labeling tasks like NER and POS tagging. It computes evaluation metrics at the **entity span level** (e.g., matching a complete multi-word entity like "United States" rather than evaluating "United" and "States" as separate entities), which is the standard NLP benchmark methodology.
* **`evaluate` (Hugging Face):** A unified API to load and compute metrics, acting as a clean wrapper around the `seqeval` library.
* **`gradio`:** An open-source library used to create user-friendly web interfaces for machine learning models. It is utilized to build a local web page with text inputs and highlighted outputs for real-time inference.
* **`accelerate`:** A library that assists with PyTorch environment configuration, enabling multi-GPU execution, mixed-precision training (`fp16`), and overall speed optimization during the training phase.

---

# 3. Phase 1: Model Training Pipeline

The training pipeline is documented in [NER_Complete_Project.ipynb](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/NER_Complete_Project.ipynb) and covers the data loading, preprocessing, architectural configuration, training, evaluation, and saving routines.

## Data Loading and Preprocessing

The training pipeline uses the **CoNLL-2003** dataset, a standard benchmark for evaluating NER models. It is loaded using the Hugging Face hub repository path `"lhoestq/conll2003"`.

### Dataset Split Sizes
According to the execution logs of the notebook, the dataset is loaded with the following splits:
* **Training Set:** $14,041$ sentences
* **Validation Set:** $3,250$ sentences
* **Test Set:** $3,453$ sentences
* **Total Dataset Size:** $20,744$ sentences

Each training sample consists of a unique identifier (`id`), a list of raw words (`tokens`), and parallel lists of labels representing parts-of-speech (`pos_tags`), syntactic chunking (`chunk_tags`), and named entity labels (`ner_tags`).

### BIO Tagging Scheme
The model uses the BIO (Begin, Inside, Outside) tagging scheme. It distinguishes the beginning of a named entity from its continuation. The full list of labels defined in the project is:

1. `O` (0): The token is outside any named entity.
2. `B-PER` (1): The token is at the beginning of a Person entity.
3. `I-PER` (2): The token is inside/continuation of a Person entity.
4. `B-ORG` (3): The token is at the beginning of an Organization entity.
5. `I-ORG` (4): The token is inside/continuation of an Organization entity.
6. `B-LOC` (5): The token is at the beginning of a Location entity.
7. `I-LOC` (6): The token is inside/continuation of a Location entity.
8. `B-MISC` (7): The token is at the beginning of a Miscellaneous entity.
9. `I-MISC` (8): The token is inside/continuation of a Miscellaneous entity.

An example training instance from the execution output of the notebook shows:
```python
{
    'id': '0', 
    'tokens': ['EU', 'rejects', 'German', 'call', 'to', 'boycott', 'British', 'lamb', '.'], 
    'ner_tags': [3, 0, 7, 0, 0, 0, 7, 0, 0]
}
```
Here, `"EU"` has label `3` (`B-ORG`), `"German"` has label `7` (`B-MISC`), `"British"` has label `7` (`B-MISC`), and all other tokens are `0` (`O`).

### Tokenization and Label Alignment
Because modern transformer models use sub-word tokenization algorithms (like WordPiece in BERT/DistilBERT), single words are frequently split into multiple sub-word tokens (e.g., the name `"Abdelrahman"` might be split into `["Ab", "##del", "##rah", "##man"]`). This creates a misalignment between the input token sequence and the original word-level `ner_tags` array.

To align the labels, the notebook implements the following preprocessing steps:
1. Map each sub-word token back to its source word index using `tokenized_inputs.word_ids(batch_index=i)`.
2. Assign special tokens (like `[CLS]` and `[SEP]`) a label index of `-100`.
3. Set the label of the **first sub-word token** of a split word to the word's original NER label.
4. Set the labels of all **subsequent sub-word tokens** of that word to `-100`.

In PyTorch, a label value of `-100` acts as a mask and is automatically ignored by the cross-entropy loss function (`CrossEntropyLoss`). This ensures that the model is only updated and evaluated based on the primary token of each word, preventing it from being penalized for predicting split sub-words.

The alignment logic is implemented in the function [tokenize_and_align_labels](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/NER_Complete_Project.ipynb#L160):

```python
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            # Special tokens get a label of -100 so they are ignored in the loss function
            if word_idx is None:
                label_ids.append(-100)
            # Set the label for the first token of each word
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            # Other sub-word tokens get -100
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs
```

---

## Model Architecture

The core model used is `distilbert-base-cased`. 
* **DistilBERT Base:** A smaller, faster, and cheaper version of BERT. It uses knowledge distillation, where a larger "teacher" model (BERT-base) trains a smaller "student" model (DistilBERT). DistilBERT contains $6$ transformer layers (instead of BERT's $12$) and $66$ million parameters, making it $40\%$ smaller and $60\%$ faster while retaining $97\%$ of BERT's original language modeling performance.
* **Cased Variant:** The cased version is essential for Named Entity Recognition because uppercase letters are strong contextual features in English for detecting names, organizations, and location entities (e.g., distinguishing "apple" the fruit from "Apple" the company).

The model is instantiated using `AutoModelForTokenClassification.from_pretrained()`, which automatically removes the pre-training language modeling head and appends a newly initialized sequence classification head (consisting of a dropout layer and a linear layer mapping the 768-dimensional token hidden states to the 9 NER classes). 

```python
model = AutoModelForTokenClassification.from_pretrained(
    model_checkpoint,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id
)
```

Upon loading, the console logs indicate that weights for the classification layer (`classifier.weight` and `classifier.bias`) are marked as `MISSING` because they must be trained from scratch, while weights relating to the language modeling task (e.g., `vocab_transform`, `vocab_projector`, etc.) are marked as `UNEXPECTED` and discarded.

---

## Training Setup & Hyperparameters

The training process is orchestrated using the Hugging Face [Trainer](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/NER_Complete_Project.ipynb#L345) and configured via [TrainingArguments](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/NER_Complete_Project.ipynb#L330):

```python
training_args = TrainingArguments(
    output_dir="./ner_distilbert_model",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=100,
    save_strategy="epoch",
    load_best_model_at_end=True,
    fp16=torch.cuda.is_available(),
)
```

### Key Training Hyperparameters:
* **`learning_rate` ($2 \times 10^{-5}$):** The step size for gradient updates, set to a low value typical for fine-tuning pre-trained transformer layers to avoid overwriting general language representations.
* **`num_train_epochs` ($3$):** The number of complete passes over the training dataset. Three epochs provide a good balance between convergence and preventing overfitting.
* **`per_device_train_batch_size` & `per_device_eval_batch_size` ($16$):** The batch size per step. A batch size of 16 is small enough to fit within standard consumer GPUs (such as RTX 2060 6GB) or cloud instances (Google Colab T4) while providing stable gradient estimates.
* **`weight_decay` ($0.01$):** L2 regularization term applied to the loss function to prevent weights from growing too large, reducing overfitting.
* **`load_best_model_at_end` (True):** Instructs the training loop to load the weights of the checkpoint that achieved the lowest validation loss at the end of training.
* **`fp16` (Mixed Precision):** Enabled conditionally depending on GPU support. It uses float16 instead of float32 precision for computations to speed up training and reduce memory consumption.
* **`DataCollatorForTokenClassification`:** Standardizes tokenized sequences inside a batch. It dynamically pads inputs in each batch to the length of the longest sentence within that batch, optimizing memory usage.

---

## Training Results & Metrics

The training loop ran for $3$ epochs, completing a total of $2,634$ steps. The metrics recorded during the training run are:

### Training Progress Log
| Epoch | Training Loss | Validation Loss | Precision | Recall | $F_1$-score | Accuracy |
| :---: | :-----------: | :-------------: | :-------: | :----: | :---------: | :------: |
| $1$   | $0.059548$    | $0.059977$      | $0.896283$| $0.908953$| $0.902574$  | $0.983645$|
| $2$   | $0.038280$    | $0.048749$      | $0.928058$| $0.933524$| $0.930783$  | $0.988026$|
| $3$   | $0.021131$    | $0.046911$      | $0.931708$| $0.939078$| $0.935378$  | $0.989000$|

### Overall Training Execution Summary
* **Global Steps:** $2,634$
* **Final Overall Train Loss:** $0.067277$
* **Training Runtime:** $145.7947$ seconds (~$2.43$ minutes)
* **Training Speed:** $288.92$ samples/sec ($18.066$ steps/sec)
* **Total floating-point operations (FLOPs):** $5.25319502290632 \times 10^{14}$

### Final Test Set Evaluation
At the end of training, the model was evaluated on the unseen test split ($3,453$ sentences) using the `seqeval` framework. The final test evaluation metrics are:

* **Precision:** $0.8807$
* **Recall:** $0.8982$
* **$F_1$-score:** $0.8894$
* **Overall Accuracy:** $0.9779$

### Mathematical Definitions of Metrics
These metrics evaluate model predictions at the entity span level (e.g., verifying if the model correctly identified the entire location name):

* **Precision ($Precision$):** The proportion of predicted entities that are actual positive entities.
  $$ \text{Precision} = \frac{TP}{TP + FP} $$

* **Recall ($Recall$):** The proportion of actual positive entities that are correctly predicted.
  $$ \text{Recall} = \frac{TP}{TP + FN} $$

* **$F_1$-score ($F_1$):** The harmonic mean of Precision and Recall, balancing both false positives and false negatives.
  $$ F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} $$

*(Where $TP$ = True Positives, $FP$ = False Positives, and $FN$ = False Negatives)*

* **Accuracy ($Accuracy$):** The ratio of correctly predicted token tags to total tokens (excluding padding tokens with label `-100`).

### Performance Analysis
An $F_1$-score of $0.8894$ on the unseen test set demonstrates high model robustness. In sequence labeling, achieving approximately $89\%$ $F_1$-score indicates that the fine-tuned DistilBERT model maintains a strong balance between Precision and Recall. It successfully minimizes false positives (incorrectly highlighting regular words as entities) and false negatives (failing to recognize a named entity). The high token-level accuracy of $97.79\%$ indicates that the model is highly precise at identifying the default `O` (Outside) tokens, which make up the majority of the text.

---

## Model Saving

The model weights and tokenizer properties are saved to disk to enable local inference in Phase 2.

Because the training arguments set `load_best_model_at_end=True`, the `Trainer` automatically loads the best performing checkpoint (epoch 3, which achieved a validation loss of $0.046911$) back into the `model` object at the end of the `train()` run.

To save the final model and tokenizer, the following calls are used:
```python
# Save the model and tokenizer to a clean local directory
trainer.save_model("./my_local_ner_model")
```
This saves the following files to the local folder [my_local_ner_model](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/my_local_ner_model):
1. **`config.json`:** A text file containing the model's structural parameters (number of attention heads, layers, dropout rates) along with the classification label-to-ID mappings (`id2label` and `label2id`).
2. **`model.safetensors`:** A binary file containing the trained weights of the DistilBERT layers and the custom token classification head. The safetensors format is a fast, safe serialization format that prevents arbitrary code execution vulnerabilities common in pickle-based weight files.
3. **`tokenizer_config.json`:** A configuration file containing tokenization parameters, special token mappings (e.g., `[UNK]`, `[PAD]`), and truncation limits.
4. **`tokenizer.json`:** A serialized representation of the fast tokenizer vocabulary, sub-word split patterns, and vocabulary merging rules.

---

# 4. Phase 2: Inference and Running the Model

The running script [running the model.py](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/running%20the%20model.py) implements the standalone deployment phase, loading the model locally and creating an interactive web interface.

## Model Loading

The script imports the necessary Hugging Face model loading and pipeline classes. It bypasses online registries and loads the tokenizer and model directly from the local filesystem directory `./my_local_ner_model`:

```python
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

# 1. Point to your local downloaded folder
model_path = "./my_local_ner_model"

# 2. Load the tokenizer and model locally
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)
```

---

## The Prediction Pipeline

The inference execution is structured around the Hugging Face `pipeline` class, initialized for token classification:

```python
ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")
```

### Aggregation Strategy
At inference time, sub-word tokenization causes the model to output classification scores for each sub-word token individually. To provide clean, word-level predictions, the `pipeline` uses `aggregation_strategy="simple"`. This strategy automatically:
1. Reconstructs split sub-words back into complete words.
2. Group consecutive tokens sharing the same entity group (e.g., "United" and "States") into a single span.
3. Aggregates the predicted score for the grouped entity (typically using the mean of the sub-word logits).

This outputs a list of dictionaries, where each dictionary represents a detected entity with its labels (`entity_group`), text span (`word`), confidence score (`score`), and character indices (`start` and `end`).

### Formatting predictions for Gradio Highlighting
Gradio's `gr.HighlightedText` component requires a specific input format to render colored label highlights alongside plain text. The input must be formatted as a list of tuples:
```python
[(text_chunk, label_string_or_None)]
```
If a text chunk is a named entity, it must be paired with its class label (e.g., `("Elon Musk", "PER")`). If the chunk is regular text, it must be paired with `None` (e.g., `(" founded ", None)`).

The [predict_entities](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/running%20the%20model.py#L15) function implements this formatting logic:

```python
def predict_entities(text):
    entities = ner_pipeline(text)
    results = []
    last_idx = 0

    for ent in entities:
        start, end = ent['start'], ent['end']
        label = ent['entity_group']
        word = text[start:end]

        # Check if there is non-entity text preceding this entity
        if start > last_idx:
            results.append((text[last_idx:start], None))

        # Append the entity with its label
        results.append((word, label))
        last_idx = end

    # Append any remaining text at the end of the sentence
    if last_idx < len(text):
        results.append((text[last_idx:], None))

    if len(results) == 0:
        return [(text, None)]

    return results
```

---

## Usage Example

The application interface is initialized and launched using the following Gradio setup:

```python
iface = gr.Interface(
    fn=predict_entities,
    inputs=gr.Textbox(lines=5, placeholder="Enter text here... e.g., 'Tim Cook is the CEO of Apple located in California.'"),
    outputs=gr.HighlightedText(label="Detected Entities"),
    title="Local Named Entity Recognition (NER)",
    description="Running entirely on your local machine! This model identifies Persons (PER), Organizations (ORG), Locations (LOC), and Miscellaneous (MISC) entities.",
    theme="default",
    examples=[
        ["Elon Musk founded SpaceX and Tesla in the United States."],
        ["The Mona Lisa is a 16th century portrait painted by Leonardo da Vinci."],
        ["Google's headquarters is situated in Mountain View, California."]
    ]
)

iface.launch(share=False)
```

### Execution Flow
1. Run the script from the terminal:
   ```bash
   python "running the model.py"
   ```
2. The script starts a local web server, typically accessible at `http://127.0.0.1:7860`.
3. The user opens the address in a web browser to interact with the interface.

### Example Inputs and Output Visualizations

* **Example 1:**
  * **Input Text:** `"Elon Musk founded SpaceX and Tesla in the United States."`
  * **Output List generated by [predict_entities](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/running%20the%20model.py#L15):**
    ```python
    [
        ("Elon Musk", "PER"),
        (" founded ", None),
        ("SpaceX", "ORG"),
        (" and ", None),
        ("Tesla", "ORG"),
        (" in the ", None),
        ("United States", "LOC"),
        (".", None)
    ]
    ```
  * **Gradio Highlighted Render:** 
    * `Elon Musk` is highlighted in **red/orange** with the tag **PER**.
    * `SpaceX` and `Tesla` are highlighted in **blue** with the tag **ORG**.
    * `United States` is highlighted in **green** with the tag **LOC**.

* **Example 2:**
  * **Input Text:** `"Google's headquarters is situated in Mountain View, California."`
  * **Output List:**
    ```python
    [
        ("Google", "ORG"),
        ("'s headquarters is situated in ", None),
        ("Mountain View", "LOC"),
        (", ", None),
        ("California", "LOC"),
        (".", None)
    ]
    ```
  * **Gradio Highlighted Render:**
    * `Google` is highlighted as **ORG**.
    * `Mountain View` and `California` are highlighted as **LOC**.

---

# 5. File Structure Reference

Here is a quick reference guide to the files involved in this project:

* **[NER_Complete_Project.ipynb](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/NER_Complete_Project.ipynb) (Jupyter Notebook):**
  The development sandbox. It manages environment setup, loads the CoNLL-2003 dataset, pre-processes labels, defines the architecture, trains the model, runs evaluations, and saves the final checkpoint.
* **[running the model.py](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/running%20the%20model.py) (Python Script):**
  The production deployment script. It loads the model locally, sets up the text prediction pipeline, structures predictions into highlighted formats, and launches the Gradio web UI.
* **[my_local_ner_model/](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/my_local_ner_model) (Directory):**
  The local model repository containing all required files exported from the training pipeline.
  * **[config.json](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/my_local_ner_model/config.json):** Configuration file defining the structural hyperparameters and entity classification label indices.
  * **[model.safetensors](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/my_local_ner_model/model.safetensors):** The serialized binary containing the fine-tuned model weights.
  * **[tokenizer_config.json](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/my_local_ner_model/tokenizer_config.json):** Tokenizer settings, special token maps, and input sequence truncation specifications.
  * **[tokenizer.json](file:///d:/Documents/6th%20October%20University/semester%208/NLP/Practical/NLP/my_local_ner_model/tokenizer.json):** The vocabulary list and fast sub-word parsing rules used by the tokenizer.
