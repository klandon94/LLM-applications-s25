"""
Author: Kenny Landon
Date: 6/6/25
Description: Project 4 - Blackjack Strategy Coach & EV Simulator

Main agent logic for Blackjack Strategy Coach & Simulator. Implements a ReAct-style agent 
using an LLM, ChromaDB retriever, and EV simulator.
"""
from openai import OpenAI
from strategy_retriever import StrategyRetriever
from ev_calculator import simulate_ev

MODEL = "gpt-4o-mini"
class BlackjackAgent:
    """
    LLM-powered Blackjack agent that reasons and acts using tool calls.
    Agent chooses between strategy_tool and ev_compare_tool using reasoning.
    """
    def __init__(self):
        """
        Initializes the Blackjack agent with its tool functions and prompt instructions.
        """
        self.ai_client = OpenAI()
        self.retriever = StrategyRetriever()
        self.tools = {
            "strategy_retrieval": self.strategy_tool,
            "ev_comparison": self.ev_compare_tool
        }
        self.prompt = """
You are a blackjack strategy expert assistant.

You have access to these tools:
- strategy_retrieval: Uses textbook basic strategy. Input format: "A9 vs 2"
- ev_comparison: Simulates expected value of actions. Input format: {"hand": [11, 9], "dealer": 2, "actions": ["hit", "stand"]}

You will receive blackjack strategy questions from users in natural language. These may include:
- "What’s the correct move with 77 vs 6?"
- "Which has better EV, hit or stand with 12 vs 3?"

You must interpret what kind of answer they want:
- If they ask for general strategy, use the strategy_tool
- If they ask about math, EV, or simulations, use ev_compare_tool

You MUST use at least one tool before giving a final answer. Do not guess strategy outcomes from memory — use a tool.

When reasoning, follow this exact format, with all components on separate lines for easier reading:

Thought: [explanation of what you're trying to do]

Action: [tool name]

Input: [tool input]

Observation: [result from tool]

Repeat the loop if needed. When confident, end with:
Final Answer: [decision or explanation], because [reasoning]
"""

    def strategy_tool(self, input_text):
        """
        Uses the ChromaDB-backed retriever to return basic strategy advice.

        Args:
            input_text (str): A string formatted as "PlayerHand vs DealerCard"

        Returns:
            str: Basic strategy recommendation and rationale, or an error message.
        """
        parts = input_text.lower().split("vs")
        if len(parts) != 2:
            return "Invalid input format for strategy_tool. Use '[player hand] vs [dealer upcard]'."
        player_hand, dealer_card = parts[0].strip(), parts[1].strip()
        result = self.retriever.query(player_hand, dealer_card)
        if result:
            return f"Basic Strategy Recommendation: {result['action'].upper()}\n\nReason: {result['reason']}"
        return "No strategy found."

    def ev_compare_tool(self, input_text):
        """
        Runs a Monte Carlo simulation to estimate the EV of actions like hit vs stand.

        Args:
            input_text (str): A JSON-like string representing hand, dealer card, and actions

        Returns:
            str: Simulated EVs for each action and the best move, or error explanation
        """
        try:
            data = eval(input_text)
            hand = data["hand"]
            dealer = data["dealer"]
            actions = data["actions"]
            # Check if hand is already busted
            hand_total = sum(hand)
            if hand_total > 21:
                return f"EV simulation not applicable: hand total is {hand_total}, which is already a bust."
            result = simulate_ev(hand, dealer)
            output = [f"Simulated EVs:"]
            for action in actions:
                output.append(f"- {action.upper()}: {result[action]}")
            best = max(actions, key=lambda a: result[a])
            output.append("") 
            output.append(f"Best action: {best.upper()} based on EV.")
            return "\n".join(output)
        except Exception as e:
            return f"Error parsing input for ev_compare_tool: {e}"

    def run_llm_loop(self, user_query):
        """
        Orchestrates the full ReAct reasoning loop with the LLM, handling tool selection and final response.

        Args:
            user_query (str): The user’s natural language input/question

        Returns:
            str: Agent's complete reasoning trace and final answer
        """
        messages = [{"role": "user", "content": user_query}, {"role": "user", "content": self.prompt}]
        trace_log = []  # Captures reasoning steps

        # Go up to 3 reasoning steps
        for _ in range(3):
            try:
                response = self.ai_client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    temperature=0.3
                )
                content = response.choices[0].message.content.strip()

                # If model jumps ahead with both an Observation and Final Answer before tool call, trim them
                if "Observation:" in content and "Final Answer:" in content:
                    parsed = self.parse_response(content)
                    if parsed["action"] and parsed["input"]:
                        content = content.split("Observation:")[0].strip()

                messages.append({"role": "assistant", "content": content})
                trace_log.append(content)

                parsed = self.parse_response(content)

                # Exit if a clean final answer was reached (no more tool calls)
                if "Final Answer:" in content and not (parsed["action"] and parsed["input"]):
                    return "\n\n".join(trace_log)

                if parsed["action"] and parsed["input"]:
                    tool_name = parsed["action"]
                    tool_input = parsed["input"]
                    if tool_name in self.tools:
                        result = self.tools[tool_name](tool_input)
                        observation = f"Observation:\n{result}"
                        messages.append({"role": "user", "content": observation})
                        trace_log.append(observation)
                        continue
                    else:
                        observation = f"Observation:\nUnknown tool '{tool_name}'"
                        messages.append({"role": "user", "content": observation})
                        trace_log.append(observation)
                        continue

                # If no action, keep reasoning
                continue

            except Exception as e:
                return f"Error during LLM interaction: {e}"

        return "\n\n".join(trace_log) + "\n\nError: Agent did not produce a Final Answer after multiple reasoning steps."

    def parse_response(self, text):
        """
        Extracts the tool action and input fields from a multi-line LLM response.

        Args:
            text (str): The raw response from the LLM

        Returns:
            dict: { "action": str or None, "input": str or None }
        """
        lines = text.strip().split("\n")
        action = input_text = None
        for line in lines:
            if line.lower().startswith("action:"):
                action = line.split(":", 1)[1].strip()
            elif line.lower().startswith("input:"):
                input_text = line.split(":", 1)[1].strip()
        return {"action": action if action else None, "input": input_text if input_text else None}