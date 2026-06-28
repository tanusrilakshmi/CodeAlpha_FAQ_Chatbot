import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq_data = {
    "what is codealpha?": "CodeAlpha is a software development company offering internships in emerging technologies.",
    "how do i submit my tasks?": "You must submit your tasks using the official submission form shared in your WhatsApp group.",
    "what are the requirements to get a certificate?": "To get a certificate, you must complete a minimum of 2 or 3 assigned tasks successfully.",
    "can i submit only one task?": "No, submitting only one task is considered incomplete, and certificates will not be issued.",
    "how should i name my github repository?": "You should name your repository exactly: CodeAlpha_ProjectName."
}
faq_questions = list(faq_data.keys())

def get_bot_response(user_query):
    user_query = user_query.lower().strip()
    all_texts = faq_questions + [user_query]
    vectorizer = TfidfVectorizer().fit_transform(all_texts)
    vectors = vectorizer.toarray()
    similarity_scores = cosine_similarity([vectors[-1]], vectors[:-1])[0]
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[best_match_idx]
    if highest_score > 0.2:
        return faq_data[faq_questions[best_match_idx]]
    return "I'm sorry, I couldn't find an answer to that specific question. Please contact services@codealpha.tech."

print("==================================================")
print("       CodeAlpha AI FAQ Chatbot Active             ")
print("==================================================")
while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ['exit', 'quit', 'bye']:
        break
    print(f"Bot: {get_bot_response(user_input)}")