"""
    Swipe-keyboard decoding (FUTO Swipe architecture, arXiv:2606.25247) with a DistilGPT2 sentence-context reranker.

    swipe.data        dataset, layout, preprocessing, augmentation, hard negatives, encoded-feature caching
    swipe.gesture     features, encoder, decoder, losses, optimizers, training loops
    swipe.search      lexicon, trie, greedy and beam decoding
    swipe.context     the contextual language model (DistilGPT2 + LoRA) and reranking
    swipe.pipeline    one swipe plus its preceding words -> ranked words
    swipe.experiments baselines and ablations
    swipe.utils       device, plotting, results loading, keyboard demo
"""
