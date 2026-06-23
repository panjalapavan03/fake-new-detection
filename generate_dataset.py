"""
Generates a starter labeled dataset (dataset/news.csv) for the Fake News Detector.

This creates a reasonably sized, realistic-style dataset by combining short
real-style and fake-style news templates across multiple topics, so the app
works out of the box. Swap this file's output for a larger public dataset
(e.g. Kaggle Fake and Real News Dataset) for production-grade accuracy --
the rest of the pipeline (app.py) does not need to change.
"""

import csv
import random
import os

random.seed(42)

topics = [
    "economy", "health", "technology", "elections", "climate", "sports",
    "education", "crime", "space", "energy", "agriculture", "transport"
]

real_templates = [
    "Officials from the {topic} sector confirmed on Tuesday that new data shows steady progress this quarter, according to a report released by the relevant ministry.",
    "A new study published in a peer-reviewed journal found measurable improvements in {topic} outcomes after the policy changes introduced last year.",
    "The government announced an updated budget allocation for {topic} programs, citing the need to address infrastructure gaps identified in a recent audit.",
    "Researchers at a leading university presented findings on {topic} trends at a conference attended by experts from over twenty countries.",
    "Local authorities released the latest statistics on {topic}, noting a gradual shift compared to figures from the previous fiscal year.",
    "An official statement confirmed that the {topic} initiative will proceed as planned after a thorough review by independent auditors.",
    "Economists tracking {topic} indicators reported a modest but consistent change, attributing it to several well-documented factors.",
    "The ministry of {topic} held a press briefing to clarify recent policy updates and answer questions from accredited journalists.",
    "A bipartisan committee reviewing {topic} regulations submitted its recommendations after months of public hearings and expert testimony.",
    "Data released by the national statistics bureau shows {topic} figures aligning closely with analyst expectations for this period.",
]

fake_templates = [
    "You won't believe what scientists DON'T want you to know about {topic} — shocking secret finally exposed!!!",
    "BREAKING: Anonymous insider reveals {topic} is part of a massive cover-up that the mainstream media refuses to report.",
    "Doctors are FURIOUS after this one {topic} trick was banned for being 'too effective', leaked documents claim.",
    "Government secretly manipulating {topic} data to control the population, whistleblower says in viral post.",
    "This miracle {topic} method cures everything overnight and Big Industry is trying to silence it.",
    "Shocking footage 'proves' {topic} conspiracy that authorities have been hiding from the public for decades.",
    "Experts who disagree with official {topic} narrative are being silenced, according to unverified claims circulating online.",
    "You won't believe this one weird {topic} fact that 'they' don't want you to see — share before it's deleted!",
    "Leaked chat allegedly shows officials plotting to fake {topic} numbers, though no evidence has been verified.",
    "Secret society accused of controlling global {topic} policy in wild theory spreading rapidly on social media.",
]

rows = []
for topic in topics:
    for t in real_templates:
        rows.append((t.format(topic=topic), 0))  # 0 = REAL
    for t in fake_templates:
        rows.append((t.format(topic=topic), 1))  # 1 = FAKE

random.shuffle(rows)

os.makedirs("dataset", exist_ok=True)
with open("dataset/news.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "label"])
    writer.writerows(rows)

print(f"Generated {len(rows)} rows -> dataset/news.csv")
