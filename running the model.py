from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
import gradio as gr

# 1. Point to your local downloaded folder
model_path = "./my_local_ner_model"

# 2. Load the tokenizer and model locally
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForTokenClassification.from_pretrained(model_path)

# 3. Create the NER pipeline
ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# 4. Define the prediction function (same as your Colab notebook)
def predict_entities(text):
    entities = ner_pipeline(text)
    results = []
    last_idx = 0

    for ent in entities:
        start, end = ent['start'], ent['end']
        label = ent['entity_group']
        word = text[start:end]

        if start > last_idx:
            results.append((text[last_idx:start], None))

        results.append((word, label))
        last_idx = end

    if last_idx < len(text):
        results.append((text[last_idx:], None))

    if len(results) == 0:
        return [(text, None)]

    return results

# 5. Build and launch the Gradio interface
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

# Launch locally (share=False keeps it strictly on your machine)
iface.launch(share=False)