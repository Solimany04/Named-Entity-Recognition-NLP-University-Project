# Named Entity Recognition (NER) Project Report

## Abdelrhman Sherif Mahmoud (202203319)

### 1. Introduction and Problem Definition
Named Entity Recognition (NER) is a foundational task in Natural Language Processing (NLP) that involves identifying and classifying key entities within text into predefined categories. This project focuses on building a lightweight, efficient, and highly accurate NER model designed to automatically extract and classify entities into four primary categories: Person (`PER`), Organization (`ORG`), Location (`LOC`), and Miscellaneous (`MISC`). The ability to accurately extract these entities is significant for downstream applications such as information retrieval, question answering, and automated document routing, providing critical structured data from unstructured text.

### 2. Dataset Description and Justification
This project utilizes the `conll2003` dataset sourced from the Hugging Face hub. The dataset employs the BIO (Begin, Inside, Outside) tagging scheme to label entities:
- `O`: Indicates that a token is outside any entity.
- `B-` prefix: Denotes the beginning of an entity.
- `I-` prefix: Denotes the continuation (inside) of an entity.
The entity categories include `PER`, `ORG`, `LOC`, and `MISC`.

The `conll2003` dataset was chosen as the standard benchmark for evaluating NER models. It provides a robust, well-annotated set of examples that ensure comprehensive model evaluation. Furthermore, its relatively compact size makes it highly suitable for rapid training and experimentation under limited hardware constraints (e.g., RTX 2060 6GB GPU or Google Colab T4 environments), allowing for an efficient iterative development cycle.

### 3. Methodology

**Preprocessing:**
The input text is tokenized using the `DistilBertTokenizerFast`, which employs sub-word tokenization to effectively handle out-of-vocabulary words. A critical preprocessing step is *label alignment*. Because the tokenizer splits words into sub-word tokens (e.g., "playing" into "play" and "##ing"), the alignment process maps the labels of subsequent sub-word tokens to `-100`. In PyTorch, a label of `-100` is automatically ignored by the cross-entropy loss function. This masking ensures that only the first token of a word receives the actual entity label, preventing the model from being penalized or over-rewarded for sub-word token predictions. Finally, dynamic padding and truncation are applied to standardize sequence lengths for efficient batching.

**Model:**
The chosen architecture is `distilbert-base-cased`. DistilBERT leverages knowledge distillation to produce a model that is 40% smaller and 60% faster than standard BERT, while retaining approximately 97% of its performance. This makes it an ideal choice for a lightweight system. A "cased" variant is strictly necessary for NER tasks, as capitalization serves as a highly informative feature for detecting named entities like names of people or organizations.

**Workflow:**
The model training is orchestrated using the Hugging Face `Trainer` API. The training pipeline utilizes the following hyperparameters to ensure stable and effective learning:
- **Epochs:** 3
- **Batch Size:** 16
- **Learning Rate:** $2 \times 10^{-5}$
- **Weight Decay:** 0.01

### 4. System Design and Interface Explanation
To facilitate user interaction and real-world applicability, the trained model is integrated into a user-friendly web application built with **Gradio**. The underlying inference pipeline utilizes the Hugging Face `pipeline` abstraction to seamlessly process raw text inputs and generate predictions. Users can input custom sentences through the web interface, and the system returns the text with dynamically highlighted entities. This design abstracts the underlying model complexities, significantly enhancing the usability and accessibility of the NER system for non-technical end-users.

### 5. Results and Evaluation
The model demonstrated strong and steady convergence during the training process. By the end of Epoch 3, the Training Loss decreased to $0.0211$, and the Validation Loss reached $0.0469$.

The final evaluation on the test set, using the `seqeval` framework, yielded the following metrics:

| Metric | Score |
| :--- | :--- |
| **Accuracy** | $0.9779$ |
| **Precision** | $0.8807$ |
| **Recall** | $0.8982$ |
| **$F_1$-score** | $0.8894$ |

The evaluation metrics are defined as follows:

$$ \text{Precision} = \frac{TP}{TP + FP} $$

$$ \text{Recall} = \frac{TP}{TP + FN} $$

$$ F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} $$

*(Where $TP$ = True Positives, $FP$ = False Positives, and $FN$ = False Negatives)*

An $F_1$-score of approximately $0.89$ indicates that the model has achieved a very strong balance between Precision and Recall. It demonstrates high accuracy in identifying correct entities (minimizing false positives) while also successfully capturing the vast majority of relevant entities (minimizing false negatives) within the text.

### 6. Conclusion and Possible Improvements
This project successfully developed and deployed a lightweight, highly efficient Named Entity Recognition (NER) system. By leveraging DistilBERT and the Hugging Face ecosystem, the resulting model achieved an impressive $F_1$-score of $0.8894$ on the `conll2003` dataset, while maintaining low computational overhead. The integration with a Gradio web interface further established a complete, user-accessible application.

To build upon this work, several future improvements can be explored:
1. **Model Upgrades:** Training with larger, more expressive architectures such as RoBERTa or DeBERTa could potentially push performance boundaries further.
2. **Hyperparameter Tuning:** Implementing systematic hyperparameter optimization (e.g., using Optuna or Ray Tune) could refine the learning rate, batch size, and weight decay for optimal convergence.
3. **Domain Adaptation:** Fine-tuning and evaluating the model on domain-specific datasets (such as medical or legal text) would assess its robustness and generalization capabilities in specialized fields.
