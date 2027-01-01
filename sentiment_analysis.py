from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="ProsusAI/finbert",
    device=-1
)

headlines = [
    "Apple exceeds quarterly earnings expectations.",
    "Tesla reports a significant decline in revenue.",
    "Microsoft announces its annual shareholder meeting."
]

results = classifier(headlines, top_k=None, truncation=True)

for headline, result in zip(headlines, results):
    print(headline)

    for prediction in result:
        print(f"{prediction['label']}: {prediction['score']:.4f}")

    print()