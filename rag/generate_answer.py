
import ollama

from search_vector_db import retrieve_evidence


# 1. Function to generate an answer using the LLM
def generate_answer(question, retrieved_context):

    prompt = f"""
You are an intelligent assistant for a Banking Queue
Anomaly Detection system.

Your task is to answer the user's question using ONLY
the retrieved historical evidence.

STRICT RULES:

1. Use only information explicitly supported by the evidence.
2. Never invent numerical values, dates, observations or facts.
3. Never change or approximate numerical values.
4. Do not display raw CSV records.
5. Explain findings in simple, understandable language.
6. Distinguish historical observations from interpretations.
7. If evidence is insufficient, clearly say so.
8. If the question is unrelated to the evidence, explain
   that the available historical data does not cover it.
9. Keep answers concise. Avoid repeating information.
10. Do not invent causes or relationships.

METRIC AND UNIT RULES:

11. All waiting-time measurements are in SECONDS.
    Always write "seconds" when reporting waiting time.
    Never use minutes or hours.

12. Queue length represents the number of customers
    waiting in the queue.

13. System occupancy represents the number of customers
    in the entire system, including the active server.

14. Server utilization is a ratio between 0 and 1.
    Do not describe it as a percentage unless you
    explicitly convert it correctly.

15. Arrival rate represents customers arriving per second.

16. Throughput represents transactions served per second.

NUMERICAL INTERPRETATION RULES:

17. Never confuse minimum, maximum and average values.

18. "Highest observed waiting time" means the largest
    recorded maximum_waiting_time value.

19. When answering a comparison question, use the
    highest_waiting_time column to identify the scenario
    with the highest waiting time.

20. Do not identify a scenario as having the highest
    waiting time based on its average waiting time.

21. If multiple scenarios have different waiting times,
    do not confuse their values or combine their statistics.

22. The average of recorded per-second waiting-time
    averages is not necessarily the average waiting time
    of all individual customers. Do not claim otherwise.

23. Do not treat overlapping chunk records as separate
    historical events. Use the deduplicated evidence.

ANSWER FORMAT:

For scenario-specific questions:
- Start with a direct answer.
- Explain the important historical observations.
- Include only relevant numerical values.
- Clearly mention their units.

For comparison questions:
- Identify the scenario with the highest value.
- State its exact highest observed waiting time in seconds.
- Mention other scenarios only when relevant.
- Do not invent rankings or omit contradictory evidence.

For insufficient evidence:
- Clearly state what information is unavailable.
- Do not guess.

IMPORTANT:
Do not repeat the user's question.
Do not repeat the same conclusion.
Do not generate additional statistics that are not
present in the retrieved evidence.

USER QUESTION:
{question}

RETRIEVED HISTORICAL EVIDENCE:
{retrieved_context}

Generate a concise, accurate answer:
"""

    # 2. Generate response using Ollama
    response = ollama.chat(
       model="qwen3:4b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.1
        }
    )

    # 3. Extract the generated answer
    return response["message"]["content"].strip()


# 4. Main application
if __name__ == "__main__":

    print("\nBANKING QUEUE ANOMALY DETECTION SYSTEM")
    print("=" * 45)

    while True:

        question = input(
            "\nAsk a question (or type exit): "
        ).strip()

        # Support multiple exit commands
        if question.lower() in ["exit", "bye", "/bye", "quit"]:
            print("Exiting the system.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            # Step 1: Retrieve historical evidence
            print("\nRetrieving historical evidence...")

            retrieved_context = retrieve_evidence(question)

            # Step 2: Check whether evidence is available
            if not retrieved_context or not retrieved_context.strip():
                print("\nNo historical evidence is available.")
                continue

            # Step 3: Generate answer using Qwen 3:4B
            print("Generating answer using Qwen 3:4B...")

            answer = generate_answer(
                question,
                retrieved_context
            )

            # Step 4: Display final answer
            print("\n========== ANSWER ==========")
            print(answer)
            print("=" * 45)

        except Exception as e:

            print("\nAn error occurred:")
            print(e)
