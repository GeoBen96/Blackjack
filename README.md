The Blackjack.py script runs a Blackjack simulation of optimal strategy (basic strategy).

The script will ouput three plots:
* Total returns
* Bet value
* True count

The code can be adjusted with the following variables.

Variables
* Number of hands played (argument of Blackjack function)
* Player's betting strategy according to the true_count, adjusted within the bet_maker function.
* Number of decks in the shoe (argument of Blackjack function)
* Basic starting bet (argument of Blackjack function)

The following are (currently) fixed properties of the code.

Fixed settings:
* Dealer hits soft 17
* Double after splitting is allowed
* Blackjack pays 3:2
* No surrenders
* The dealer receives the hole card and checks for dealer blackjack before the player plays
* Hands consist only of the dealer and one player
* There is no insurance
