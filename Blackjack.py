# BLACKJACK GAME

'''
Parameters to include:

Payout for blackjack (3:2 or otherwise)
Dealer hits/stands soft 17
Surrender (if NHC is not in play then this is only possible after dealer has checked for blackjack)
Double after split (generally allowed)
Doubling can be restricted to 9, 10 or 11
Multiple splitting
No Hole Card rule (dealer does not receive second card until players are finished,
    increases house odds due to late appearance of blackjack (by about 0.11%).
    This rule means more conservative play is optimal.)
    Rule is typical in UK/Europe, uncommon in US.
    To clarify, in the US, the dealer's second card is dealt (face down) with the others.
    If the face up card is a 10-value card, the dealer immediately 'peeks' at the face down card
    If the dealer has Blackjack, they reveal it immediately before any doubling/splitting can occur.
    
    In the UK/Europe, with the NHC rule in play, the dealer does not even receive a second card with the deal.
    This allows a player to lose more money because the dealer's blackjack could be revealed later.
Insurance
Number of dealer's cards we can see
Number of decks in the shoe
The point at which the cut card (warning card) appears in the shoe


Gameplay to consider:

Betsize is chosen
Hand is dealt (one of dealer's cards remains hidden)
Player makes decision (hit, stand, double, split, surrender)
Possible extra card(s) dealt
Possible extra decision of (hit, stand)
Dealer reveals card (round ends)


Default rules:

6 decks
3:2 Blackjack payout
Hit on soft 17
+
Doubling down
Double after split
Splitting up to three times
Dealer stands on hard 17 or higher

Procedure of the code:
1. The deal function takes the shoe and returns the player's hand and the dealer's hand
    (Note that we could include the following functionality here: this function should fail if there are too few cards left in the shoe,
    in which case, the shoe can be reshuffled with the discarded cards.)
2. We check if the player or the dealer has blackjack in which case the round ends immediately.
3. We check if the player's hand needs to split. 
    After this step, the initial hand variable should be a list of lists.
    At this stage, each of the hands in the list should be exactly two cards long, since we have not updated the hands yet.
4. We now update each of the hands in the list according to basic strategy.
    At this point we can be sure that none of the hands should split.
    UNLESS, we have exceeded the split count, but the strategy function should account for this.
    We also need to make sure the right bets are assigned to each hand.
    If basic strategy tells us to double, we need to indicate this in the hand.
5. If all of the hands go bust, the round ends without updating the dealer's hand
    Note, this could change if we intend to simulate other players at the table.
6. If we have at least one hand which is not bust, we update the dealer's hand.
7. We compare each of the surviving player's hand to the dealer's hand.
8. We output the sum of the payoffs of each of the hands.
'''


import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

### generate_shoe takes as input the number of decks in the shoe.
def generate_shoe(n):
    # deck = list(range(1,14))*4
    suit = ['A',2,3,4,5,6,7,8,9,10,'J','Q','K']
    # Experimenting with removing certains cards from the deck:
    # suit = ['A',3,4,5,6,7,8,9,10,'J','Q','K']
    deck = suit*4
    # n = 4 # Number of decks in the shoe
    shoe = deck*n # shoe is multiple decks
    random.shuffle(shoe) # the shoe should always be well shuffled (this allows us to use pop() later.)
    # print(shoe)
    return shoe

### From the remaining shoe, return the players_hand, the dealer_card (dealer up card) and the hole_card (dealer down card)
def deal(shoe):
    player_hand = [shoe.pop() for _ in range(2)]
    dealer_card = shoe.pop()
    hole_card = shoe.pop()
    return player_hand, dealer_card, hole_card

### count_shoe function takes the shoe and outputs the running_count and true_count (using the hi-lo counting system)
def count_shoe(shoe, decks):
    shoe = np.array(shoe).astype('<U2')
    low_cards = ['2', '3', '4', '5', '6']
    high_cards = ['10', 'J', 'Q', 'K', 'A']
    low_card_count = decks*20 - np.sum(np.isin(shoe, low_cards)) # number of low cards seen already
    high_card_count = decks*20 - np.sum(np.isin(shoe, high_cards)) # number of high cards seen already
    running_count = low_card_count - high_card_count
    true_count = running_count / (len(shoe)/52)
    return running_count, true_count

### Returns a multiplier for the basic bet depending on the true count.
def bet_maker(true_count):
    if true_count < -2:
        return 0
    elif -2 <= true_count < 0:
        return 0
    elif 0 <= true_count <= 1:
        return 1
    elif 1 < true_count <= 2:
        return 2
    elif 2 < true_count <= 3:
        return 4
    elif 3 < true_count <= 4:
        return 8
    elif 4 < true_count:
        return 12
    else:
        raise ValueError(f'Error: the true count is not in the expected range. The true count is {true_count}.')

### Functions to determine the value of cards and hands
def card_value(card):
    if isinstance(card, int):
        return card
    elif card == 'A':
        return 11
    elif card in ['J', 'Q', 'K']:
        return 10
    else:
        raise TypeError(f'Error: card is not of the required type! The value of the culprit is {card}')

### Note that the ouput of hand_value is a tuple, where the first entry is a number or 'Blackjack', 
# and the second is a boolean indicating if the value is soft.
def hand_value(hand): 
    soft = False # Indicates if there are still two possible values the hand can take. (False by default)
    
    if len(hand) < 2: # A hand should be a list of at least two cards
        # raise ValueError(f'Error: A hand should always have at least two cards. This hand has length {len(hand)}.')
        output = card_value(hand[0])
        
    value = sum(card_value(card) for card in hand) # Give a value for the hand before soft totals need to be considered.
    if value > 21 and 'A' not in hand: # A value more than 21 with no aces is hard and is bust.
        return value, soft
        
    if value == 21 and len(hand) == 2:
        output = 'Blackjack'
    elif 'A' not in hand: 
        output = value # This is never a soft total
    elif 'A' in hand:
        if value - 10*(hand.count('A')-1) > 21:
            value = value -10*(hand.count('A')) # We are counting all aces as 1, so this value is hard
            output = value
        else:
            soft = True
            value = value -10*(hand.count('A') - 1) # We have one ace which still has value 11, so the hand is soft
            output = value
    else:
        raise ValueError(f'Error: the hand does not contain expected items. The hand is {hand}.')
        
    return output, soft

### The compare function will output the multiplier of the initial bet on the hand
# It account for blackjacks but not doubling!
def compare(player_hand, dealer_hand, hands):
    ### Currently outputs the multiplier of the initial bet that is played according to the result.
    ### Double downs handled in the run_game function
    was_split = len(hands) > 1
    
    player_val = hand_value(player_hand)[0]
    dealer_val = hand_value(dealer_hand)[0]

    if player_val == 'Blackjack':
        if dealer_val == 'Blackjack':
            return 0
        else:
            return 1.5
        
    player_score = 21 if player_val == 'Blackjack' else player_val
    dealer_score = 21 if dealer_val == 'Blackjack' else dealer_val

    if player_score > 21:
        return -1
    if dealer_score > 21:
        return 1
    if dealer_score < player_score:
        return 1
    if player_score < dealer_score:
        return -1
    return 0

def strategy(hand, dealer_card, split_count):
    # This function should be run after the initial dealing of cards and each time a decision needs to be made

    # If surrendering is available, decide whether that should happen
    # [insert surrender condition here]

    # Decide if the hand should be split, this is always when the hand has length 2
    # If the hand should be split then we effectively play multiple hands

    move = None # Initialise move variable to be none in preparation for modifying it later
    soft = False ### By default in case this doesn't get assigned for some reason.

    hand_val, soft = hand_value(hand)
    if hand_value(hand)[0] == 'Blackjack':
        return 'Stand'
    
    card_val = card_value(dealer_card)

    # Hard totals
    if not soft:
        if hand_val >= 17:
            return 'Stand'
        elif 13 <= hand_val <= 16:
            if card_val >= 7:
                return 'Hit'
            else:
                return 'Stand'
        elif hand_val == 12:
            if 4 <= card_val <= 6:
                return 'Stand'
            else:
                return 'Hit'
        elif hand_val == 11:
            move = 'Double'
        elif hand_val == 10:
            if card_val <= 9:
                move = 'Double'
            else:
                return 'Hit'
        elif hand_val == 9:
            if 3 <= card_val <= 6:
                move = 'Double'
            else:
                return 'Hit' 
        elif 3 <= hand_val <= 8:
            return 'Hit'
        else:
            raise ValueError(f'Error: The value of the hand is unexpected. The hand is {hand} and has value {hand_val}.')
        
        if len(hand) > 2 and move == 'Double':
            return 'Hit'
        elif len(hand) == 2:
            return move
        else:
            raise ValueError(f'Error: hand is not of the expected length. The hand is {hand}.')

    elif soft:
        if hand_val == 12:
            return 'Hit'
        elif 13 <= hand_val <= 14:
            if 5 <= card_val <= 6:
                move = 'DoubleH'
            else:
                return 'Hit'
        elif 15 <= hand_val <= 16:
            if 4 <= card_val <= 6:
                move = 'DoubleH'
            else:
                return 'Hit'
        elif hand_val == 17:
            if 3 <= card_val <= 6:
                move = 'DoubleH'
            else:
                return 'Hit'
        elif hand_val == 18:
            if 2 <= card_val <= 6:
                move = 'DoubleS'
            elif 7 <= card_val <= 8:
                return 'Stand'
            else:
                return 'Hit'
        elif hand_val == 19:
            if card_val == 6:
                move = 'DoubleS'
            else:
                return 'Stand'
        elif hand_val in [20,21]:
            return 'Stand'
        
        if move in ['DoubleH', 'DoubleS']:
            if len(hand) == 2:
                return 'Double'
            elif move == 'DoubleH':
                return 'Hit'
            elif move == 'DoubleS':
                return 'Stand'
            else:
                raise ValueError(f'Error: the move does not appear to be valid. The move is {move}.')
        
def dealer_strategy(dealer_hand, shoe): # This function modifies the dealer hand in place, rather than returning 'Hit' or 'Stand'
    dhv = hand_value(dealer_hand)

    while True:
        score, soft = hand_value(dealer_hand)

        if score <= 16:
            dealer_hand.append(shoe.pop())

        elif score == 17 and soft:
            dealer_hand.append(shoe.pop())

        else:
            break
    return dealer_hand

### returns the modified hand, according to basic strategy
def players_turn(hand, dealer_card, shoe, split_count):
    # dealer_hand = [dealer_card, hole_card]
    # multiplier = 1
    while True:
        play = strategy(hand, dealer_card, split_count) # play can take values in ['Hit', 'Stand', 'Double', 'Split', 'Surrender']
        if play == 'Stand' or hand_value(hand)[0] > 21:
            break
        elif play == 'Hit':
            hand.append(shoe.pop())
        elif play == 'Double':
            hand.append(shoe.pop())
            # multiplier = 2
            break
        else:
            raise ValueError(f'The expected error has occurred. The hand is {hand}, the play is {play}. The hand value is {hand_value(hand)}')
    return hand

### The split function returns True when the hand should be split, and False otherwise
# This function should only be called in the case that the hand consists of two identical value cards.
def split(hand, dealer_card, split_count):
    # print(f'The value of the hand which we are deciding to split is {hand}.')
    if card_value(hand[0]) != card_value(hand[1]):
        raise ValueError(f'Error: The two cards in the hand do not have the same value. The hand consists of {hand[0]} and {hand[1]}.')

    if split_count >= 3:
        return False
    
    if hand[0] == 'A':
        return True
    elif card_value(hand[0]) == 10:
        return False
    elif hand[0] == 9:
        if card_value(dealer_card) in [7,10,11]:
            return False
        else:
            return True
    elif hand[0] == 8:
        return True
    elif hand[0] == 7:
        if card_value(dealer_card) >= 8:
            return False
        else:
            return True
    elif hand[0] == 6:
        if card_value(dealer_card) >= 7:
            return False
        else:
            return True
    elif hand[0] == 5:
        return False
    elif hand[0] == 4:
        # This case (and the case of sixes, threes and twos) as it is written here 
        # relies on the rules allowing doubling after splitting (DAS)
        if dealer_card in [5,6]:
            return True
        else:
            return False
    elif hand[0] in [2,3]:
        # print(f'We have succesfully identified that hand[0] is {hand[0]} which is in [2,3].')
        # print(f'We are comparing this to the dealer_card which has value {dealer_card}.')
        if card_value(dealer_card) >= 8:
            return False
        else:
            return True
    else:
        raise ValueError(f'Error: The value of the card is not in the expected range. The value of the card is {hand[0]}')

### This function takes a player hand and returns a list of hands after all splitting has occurred.
def splitting(player_hand, dealer_card, shoe, split_count = 0, max_split_count = 3):
    # print(split_count)
    # if player_hand[0] == player_hand[1] and strategy(player_hand, dealer_card, split_count) == 'Split' and split_count < max_split_count:
    if player_hand[0] == player_hand[1] and split(player_hand, dealer_card, split_count) == True and split_count < max_split_count:
        hand_a = [player_hand[0], shoe.pop()]
        # print(f'hand_a is {hand_a}.')
        hand_b = [player_hand[1], shoe.pop()]
        # print(f'hand_b is {hand_b}.')
        return (
            splitting(hand_a, dealer_card, shoe, split_count + 1) +
            splitting(hand_b, dealer_card, shoe, split_count + 1)
                )
    else:
        return [player_hand]

# player_hand, dealer_card, hole_card = deal(shoe)

### The run_game function should return the payoff from the game, given the player_hand and dealer_hand
# It should also include the splitting functionality, which means we may be comparing multiple hands with the dealer's hand
def run_game(player_hand, dealer_card, hole_card, shoe, bet = 1, max_splits = 3):
    multiplier = 1
    hands = []
    dealer_hand = [dealer_card, hole_card]
    dealer_value = hand_value(dealer_hand)
    player_value = hand_value(player_hand)

    if dealer_value[0] == 'Blackjack' or player_value[0] == 'Blackjack':
        # print(f"The dealer's hand is {dealer_hand}.")
        # print(f"The player's hand is {player_hand}.")
        return bet * compare(player_hand, dealer_hand, hands)
    
    hands = splitting(player_hand, dealer_card, shoe)
    results = []
    for hand in hands:
        hand = players_turn(hand, dealer_card, shoe, split_count = max_splits)
        # print(hand_value(hand))

    if any(hand_value(hand)[0] == 'Blackjack' for hand in hands) or any(hand_value(hand)[0] <= 21 for hand in hands):
        dealer_hand = dealer_strategy(dealer_hand, shoe)
        if strategy(hand[0:2],dealer_card,0) == 'Double':
            results.append(2 * bet * compare(hand, dealer_hand, hands))
        else:
            results.append(bet* compare(hand,dealer_hand, hands))
    else:
        results.append(bet*compare(hand,dealer_hand, hands))    

    # print(f"The dealer's final hand is {dealer_hand}.")
    # print(f"The player's set of hands is {hands}.")
    total = np.sum(results)
    # print(f'The final total from the hand is {total}.')

    return total

### Run a simulation of blackjack with n total hands played and a shoe of m decks, and a basic bet of bet
def Blackjack(hand_count, decks, basic_bet):
    shoe = generate_shoe(decks)
    outcomes = []
    hand_counter = 0
    bets = []
    true_counts = []

    pbar = tqdm(total = hand_count, desc = 'Simulating Blackjack', unit = 'hand')

    while hand_counter < hand_count:
        if len(shoe) > 20:
            hand_counter += 1
            
            ## Evaluate the true count
            _ , true_count = count_shoe(shoe, decks)
            true_counts.append(true_count)
            
            ## Evaluate the current desired bet
            bet = basic_bet * bet_maker(true_count)
            # bet = basic_bet
            bets.append(bet)
            
            player_hand, dealer_card, hole_card = deal(shoe)
            
            outcome = run_game(player_hand, dealer_card, hole_card, shoe, bet, 3)
            outcomes.append(outcome)
            pbar.update(1)
        else:
            # if hand_counter%5 == 0:
            #     print(f'Regenerating the shoe.')
            shoe = generate_shoe(decks)
    return outcomes, bets, true_counts

### Run the complete game loop
outcomes, bets, true_counts = Blackjack(10000, 8, 1)


### The following lines of code are a testing environment for individual hands.

# shoe = generate_shoe(1)

# player_hand = [2,3]
# dealer_card = 9
# hole_card = 4
# outcome = run_game(player_hand, dealer_card, hole_card, 1, 3)
# print(outcome)

# shoe = generate_shoe(1)

# deal(shoe)


### Uncomment the following lines of code for the monte carlo test to run a large number of simulated hands

# outcomes = []
# for i in range(10000):
#     shoe = generate_shoe(1)
#     player_hand, dealer_card, hole_card = deal(shoe)
#     outcome = run_game(player_hand, dealer_card, hole_card, shoe, 1, 3)
#     outcomes.append(outcome)
#     # print(outcome)
#     # print(outcomes)

# outcomes = []
# hand_count = 10000000
# hand_counter = 0
# shoe = generate_shoe(2)
# # cut_card = random.randint(30,50)
# while hand_counter < hand_count:
#     if len(shoe) > 2*10:
#         hand_counter += 1
#         player_hand, dealer_card, hole_card = deal(shoe)
#         outcome = run_game(player_hand, dealer_card, hole_card, shoe, 1, 3)
#         outcomes.append(outcome)
#     else:
#         shoe = generate_shoe(2)
#         # cut_card = random.randint(30,50)


print(np.sum(outcomes))
# print(outcomes)
cum_sum = np.cumsum(outcomes)
print(cum_sum)
plt.plot(cum_sum)
plt.show()

plt.plot(bets)
plt.show()

plt.plot(true_counts)
plt.show()