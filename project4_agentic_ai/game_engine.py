"""
Author: Kenny Landon
Date: 6/6/25
Description: Project 4 - Blackjack Strategy Coach & EV Simulator

Game logic module for Blackjack Agentic AI. Handles card dealing, initial hands, and hand value calculation.
"""
import random

def deal_card():
    """
    Deals a single card (2–11). Face cards are treated as 10.

    Returns:
        int: value of the dealt card
    """
    return random.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11])

def initial_deal():
    """
    Returns a starting hand of two cards.

    Returns:
        list[int]: two-card blackjack hand
    """
    return [deal_card(), deal_card()]

def hand_value(hand):
    """
    Computes the total value of a blackjack hand, adjusting for aces.

    Args:
        hand (list[int]): list of card values

    Returns:
        int: best hand value (≤21 if possible)
    """
    value = sum(hand)
    aces = hand.count(11)
    while value > 21 and aces:
        value -= 10
        aces -= 1
    return value