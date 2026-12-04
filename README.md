# Predicting Music Genre from Lyrics

Can you tell a song's genre just from its lyrics? I built a text classifier to find out, using 28,000+ songs across seven genres.

**Course:** IST 736 Text Mining, Syracuse University · **Solo project**
**Tools:** Python, Google Colab, pandas, scikit-learn, matplotlib, seaborn, wordcloud

---

## The problem

Streaming platforms like Spotify tag songs by genre to power search, playlists, and recommendations. Tagging by hand doesn't scale, and audio-based tagging ignores what the words are actually saying. I wanted to see how much signal lyrics carry on their own, and whether a lyrics-based model could be a useful add-on to existing tagging.

## The data

[Music Dataset: Lyrics and Metadata from 1950 to 2019](https://data.mendeley.com/datasets/3t9vbwxgr5/3) (Moura et al., 2020), lyrics sourced from the Genius API. I used the copy posted on Kaggle.

| Genre | Songs |
|---|---|
| Pop | 7,042 |
| Country | 5,445 |
| Blues | 4,604 |
| Rock | 4,034 |
| Jazz | 3,845 |
| Reggae | 2,498 |
| Hip hop | 904 |

Pop outnumbers hip hop about 8 to 1. That imbalance shaped most of my decisions. The dataset isn't included here. Download it from the link above to run the notebook.

## What I did

1. **Turned lyrics into numbers** with TF-IDF (top 5,000 terms). I also compared plain word counts (bag-of-words) and TF-IDF with two-word phrases (bigrams).
2. **Split the data 80/20**, keeping each genre's share the same in both sets.
3. **Trained two models:** Multinomial Naive Bayes and a Linear SVM. I gave the SVM balanced class weights so it wouldn't just guess pop.
4. **Tuned both models** (SVM `C`, Naive Bayes `alpha`) and checked train vs. test scores for overfitting and underfitting.
5. **Judged models on macro F1, not accuracy.** Accuracy hides how badly a model does on small genres.

## Results

| Model | Accuracy | Macro F1 | Hip hop recall |
|---|---|---|---|
| Naive Bayes (baseline) | 0.37 | 0.30 | 0.18 |
| SVM, balanced | 0.35 | 0.34 | 0.46 |
| SVM, balanced + bigrams | 0.34 | 0.35 | 0.54 |
| **SVM, balanced, tuned (C=0.1)** | **0.37** | **0.37** | **0.70** |

![Confusion matrix](images/confusion_matrix.png)

**What stood out:**

- **Accuracy can be misleading.** Naive Bayes scored well on accuracy because it mostly guessed pop. Balancing the classes made the model fairer across genres, even when accuracy didn't move much.
- **Hip hop was the genre the model caught most often.** The tuned SVM found 70% of hip hop songs, though only about 3 in 10 of its hip hop guesses were right.
- **Country was the model's "default guess."** It was predicted 265 more times than it actually appeared, pulling in pop and blues songs.
- **Bigrams helped hip hop the most**, suggesting two-word phrases capture style that single words miss.

![Word clouds](images/wordclouds_hiphop_country.png)

**Looking past the numbers:** once profanity was filtered out of the word clouds, hip hop's most common words ("come," "know," "cause," "time") looked a lot like country's. That suggests hip hop stands out mostly because of its slang and profanity.

> **A note on ethics:** I filtered profanity from the word clouds for presentation, but kept it in the training data. It's a real part of how some genres use language. Removing it would have changed what the model learned and made the results misleading.

## Takeaway

Lyrics carry real but limited signal about genre. A lyrics model can't replace audio or human tagging, but it could add value alongside them, especially for genres with distinct vocabulary like hip hop.

## What I'd do next

- Combine lyrics with audio features
- Try word embeddings or a transformer model instead of TF-IDF
- Look into why country, pop, and rock blur together

## Files

| File | What it is |
|---|---|
| `notebooks/genre_classifier.ipynb` | Full analysis |
| `report/final_report.docx` | Written report |
| `report/final_presentation.pdf` | Slide deck (PDF; recorded video clips not included) |
| `images/` | Charts used above |
