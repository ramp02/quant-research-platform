"""Stage 5: order books, recorded from the exchange and turned into features.

The recorder (:mod:`.recorder`) keeps every frame of the market data feed exactly as it arrived;
the store (:mod:`.store`) parses the frames into books and trades, and :mod:`.quality` checks them.
The feature engine (:mod:`.features`) computes order-book features one event at a time, the same
code for research (by replaying a recording) and for live trading. :mod:`.evaluate` measures them
without letting the future in, :mod:`.synthetic` makes markets whose answers are known, and
:mod:`.commands` is ``quantlab lob``.
"""
