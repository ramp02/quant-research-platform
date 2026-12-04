"""Stage 6: trading the order-book model live against the exchange.

The binary order protocol (:mod:`.protocol`) and a TCP session (:mod:`.session`); features computed
frame by frame exactly as research replays them (:mod:`.feed`); the model saved as text
(:mod:`.model`); risk limits and a kill switch (:mod:`.risk`); the trader itself, a state machine
that runs live, on paper and in the tests alike (:mod:`.trader`); the live driver (:mod:`.runner`);
and what a run did, checked against replay and the exchange's ledger (:mod:`.report`).
"""
