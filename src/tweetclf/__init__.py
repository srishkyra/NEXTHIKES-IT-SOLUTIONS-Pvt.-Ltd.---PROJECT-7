"""tweetclf: disaster-tweet classifier.

Layout (imports point downwards only; the contract is in .importlinter):

    tweetclf.app                    Flask service (needs flask)
    tweetclf.inference | .train     scoring side | fitting side, never import each other
    tweetclf.pipeline               features + calibrated model + decision rule
    tweetclf.features | .models     fitted feature extractor | calibrated model and decision rule
    tweetclf.preprocessing | .io    the ONE text-preparation module | files, hashes, metadata
"""

__version__ = "1.0.0"
