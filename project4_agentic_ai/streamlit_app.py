"""
Author: Kenny Landon
Date: 6/6/25
Description: Project 4 - Blackjack Strategy Coach & EV Simulator

Streamlit interface for Blackjack Agentic AI Project.
Supports Coach mode (LLM agent driven strategy advice) and Game mode (playable hand with agent suggestions).
"""
import streamlit as st
from blackjack_agent import BlackjackAgent
from game_engine import deal_card, initial_deal, hand_value

st.set_page_config(page_title="Blackjack Agent", layout="centered")
st.title("♠️ Blackjack Strategy Assistant ♠️")
st.sidebar.title("Mode Selection")
mode = st.sidebar.radio("Select Mode:", ["Coach Mode", "Game Mode"], index=0)

# Initialize agent and session state variables
if "agent" not in st.session_state:
    st.session_state.agent = BlackjackAgent()

if "coach_logs" not in st.session_state:
    st.session_state.coach_logs = []

if "player" not in st.session_state or "dealer" not in st.session_state:
    st.session_state.player = []
    st.session_state.dealer = []
    st.session_state.agent_thoughts = []
    st.session_state.player_standing = False
    st.session_state.game_over = False

def is_safe(client, user_input: str) -> bool:
    """
    Calls OpenAI Moderation API to determine whether user_input should be flagged.

    Args:
        client (OpenAI): OpenAI client instance
        user_input (str): The user's question or input

    Returns:
        bool: True if input is safe, False if flagged
    """
    try:
        response = client.moderations.create(input=user_input, model="omni-moderation-latest")
        result = response.results[0]

        if result.flagged:
            flagged_categories = [category for category, flagged in dict(result.categories).items() if flagged]
            st.warning("⚠️ Input flagged as unsafe. Please try again.")
            st.info("Categories flagged: " + ", ".join(flagged_categories))
            return False
        return True
    except Exception as e:
        st.error(f"Moderation check failed: {e}")
        return False

# ---------------------------- Coach Mode ----------------------------
if mode == "Coach Mode":
    st.subheader("Ask the Blackjack Expert")
    user_question = st.text_input("Ask a question about specific blackjack strategy scenarios:")

    if user_question:
        if is_safe(st.session_state.agent.ai_client, user_question):
            with st.spinner("Thinking..."):
                result = st.session_state.agent.run_llm_loop(user_question)
            st.session_state.coach_logs.append((user_question, result))

    if st.session_state.coach_logs:
        st.markdown("---")
        st.subheader("Conversation History")
        for i, (q, a) in enumerate(st.session_state.coach_logs):
            st.markdown(f"**You:** {q}")
            st.markdown(f"**Agent:**\n{a.strip()}")
            st.markdown("---")

# ---------------------------- Game Mode ----------------------------
else:
    st.subheader("Hand Simulation Mode")
    st.markdown("Play a single hand of blackjack. You can ask the agent for advice on your next move. Only hit and stand actions are currently available.")

    if st.button("New Hand"):
        st.session_state.player = initial_deal()
        st.session_state.dealer = [deal_card()]
        st.session_state.player_standing = False
        st.session_state.game_over = False
        st.session_state.agent_thoughts = []

    player = st.session_state.player
    dealer = st.session_state.dealer

    if player and dealer:
        st.write(f"**Your Hand**: {player} (value: {hand_value(player)})")
        st.write(f"**Dealer Shows**: {dealer[0]}")

        if not st.session_state.game_over:
            if not st.session_state.player_standing:
                if st.button("Ask Agent for Advice"):
                    query = f"What should I do with {player} against dealer {dealer[0]}?"
                    result = st.session_state.agent.run_llm_loop(query)
                    st.session_state.agent_thoughts.append(result)
                    st.markdown(f"```markdown\n{result}\n```")

                if st.button("Hit"):
                    player.append(deal_card())
                    if hand_value(player) > 21:
                        st.session_state.game_over = True
                        st.error("You busted! Dealer wins.")

                if st.button("Stand"):
                    st.session_state.player_standing = True
            else:
                while hand_value(dealer) < 17:
                    dealer.append(deal_card())

                p_val = hand_value(player)
                d_val = hand_value(dealer)
                st.write(f"**Dealer Final Hand**: {dealer} (value: {d_val})")

                if d_val > 21 or p_val > d_val:
                    st.success("You win!")
                elif p_val < d_val:
                    st.error("Dealer wins.")
                else:
                    st.info("Push. It's a tie.")

                st.session_state.game_over = True

        if st.session_state.agent_thoughts:
            st.markdown("---")
            st.subheader("Agent Reasoning Log")
            for i, log in enumerate(st.session_state.agent_thoughts):
                st.markdown(f"**Step {i+1}:**")
                st.markdown(f"```markdown\n{log}\n```")

        if st.session_state.game_over:
            st.info("Game over. Press 'New Hand' to play again.")