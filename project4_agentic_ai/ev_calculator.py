"""
Author: Kenny Landon
Date: 6/6/25
Description: Project 4 - Blackjack Strategy Coach & EV Simulator

Tool to estimate expected value (EV) of hitting or standing based on simulated outcomes.
"""
import random
from game_engine import hand_value

# 3 of the 10s represent Jack, Queen, and King cards
CARD_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 11]

def simulate_dealer(dealer_hand):
    """
    Simulates the dealer's play according to standard rules.

    Args:
        dealer_hand (list[int]): Starting hand of the dealer

    Returns:
        int: Final hand value
    """
    value = sum(dealer_hand)
    aces = dealer_hand.count(11)
    while value < 17:
        card = random.choice(CARD_VALUES)
        dealer_hand.append(card)
        value += card
        # Accounts for A having a value of either 11 or 1
        if value > 21 and 11 in dealer_hand:
            value -= 10
            aces -= 1
            dealer_hand[dealer_hand.index(11)] = 1
    return value

def simulate_ev(player_hand, dealer_card, simulations=10000):
    """
    Simulates expected value of HIT vs STAND actions.

    Args:
        player_hand (list[int]): Current player's hand
        dealer_card (int): Dealer's visible card
        simulations (int): Number of trials to run per action

    Returns:
        dict: Estimated EVs for 'hit' and 'stand'
    """
    stand_wins = stand_losses = stand_pushes = 0
    hit_wins = hit_losses = hit_pushes = 0

    for _ in range(simulations):
        # Evaluate stand outcome
        p_val = hand_value(player_hand)
        dealer_hand = [dealer_card, random.choice(CARD_VALUES)]
        d_val = simulate_dealer(dealer_hand.copy())

        if p_val > 21:
            stand_losses += 1
        elif d_val > 21 or p_val > d_val:
            stand_wins += 1
        elif p_val < d_val:
            stand_losses += 1
        else:
            stand_pushes += 1

        # Evaluate hit outcome
        for card in CARD_VALUES:
            new_hand = player_hand + [card]
            p_val = hand_value(new_hand)
            dealer_hand = [dealer_card, random.choice(CARD_VALUES)]
            d_val = simulate_dealer(dealer_hand.copy())

            if p_val > 21:
                hit_losses += 1
            elif d_val > 21 or p_val > d_val:
                hit_wins += 1
            elif p_val < d_val:
                hit_losses += 1
            else:
                hit_pushes += 1

    ev_hit = (hit_wins - hit_losses) / (hit_wins + hit_losses + hit_pushes)
    ev_stand = (stand_wins - stand_losses) / (stand_wins + stand_losses + stand_pushes)

    return {"hit": round(ev_hit, 3), "stand": round(ev_stand, 3)}

if __name__ == '__main__':
    print(simulate_ev([10, 10], 6))

    print(simulate_ev([11, 8], 10))