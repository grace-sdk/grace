import contextlib

# Side-effect imports: each builder registers itself on import. The PL one
# needs nltk; without it (no 'grace-sdk[pl]') the PL representation is simply
# unavailable.
with contextlib.suppress(ImportError):
    import grace.symbolic_reasoning.horty.logic.builder.pl  # PLTheoryBuilder
import grace.symbolic_reasoning.horty.logic.builder.nl  # noqa: F401  # NLTheoryBuilder
