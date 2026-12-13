# Viva Preparation - be ready to explain these in your own words

1. **Why TF-IDF?** Models need numbers. TF-IDF scores a word high if it is frequent in a tweet but rare across all tweets, so informative words (delay, rude) outweigh common ones.
2. **Why bigrams?** "not good" has the opposite meaning of "good"; two-word phrases capture that.
3. **Why did you keep "not", "no", "never"?** They flip sentiment. Standard stopword lists remove them, which would hurt accuracy.
4. **Lemmatization vs stemming?** Lemmatization gives real base words (delayed -> delay); stemming just chops endings and can create non-words.
5. **Why remove duplicates?** Same tweet in train and test = data leakage = inflated score.
6. **Why fit the vectorizer only on the training set?** Otherwise test data influences the vocabulary/IDF (leakage).
7. **Why not just use accuracy?** Classes are imbalanced (~63% negative). Always predicting "negative" gives ~63% accuracy. Macro F1 treats every class equally.
8. **What does class_weight="balanced" do?** Gives mistakes on small classes a bigger penalty so the model does not ignore them.
9. **Precision vs recall?** Precision: of tweets predicted "negative", how many really are. Recall: of all truly negative tweets, how many were found.
10. **Why save the vectorizer too?** New text must be converted with the exact same vocabulary/weights used in training.
11. **Why is Neutral the hardest class?** It has fewer examples and overlaps in wording with both other classes (see the confusion matrix).
12. **How does Naive Bayes work?** Applies Bayes' rule assuming words are independent given the class - simple, fast, strong baseline for text.
13. **Why is SVM probability different in the app?** LinearSVC has no predict_proba; the app converts decision scores with softmax.
14. **Limitations?** Sarcasm, imbalance, airline-only domain, no emoji understanding.
15. **How would you improve it?** Oversampling/SMOTE, transformer models (DistilBERT), emoji handling, more tuning.
