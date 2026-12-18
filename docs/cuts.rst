Cuts
====

Overview
********

Audio cuts are one of the main Lhotse features.
Cut is a part of a recording, but it can be longer than a supervision segment, or even span multiple segments.
The regions without a supervision are just audio that we don't assume we know anything about - there may be silence,
noise, non-transcribed speech, etc.
Task-specific datasets can leverage this information to generate masks for such regions.

.. autoclass:: lhotse.cut.Cut
    :no-members:
    :no-special-members:
    :noindex:

.. autoclass:: lhotse.cut.CutSet
    :no-members:
    :no-special-members:
    :noindex:

Types of cuts
*************

There are three cut classes: :class:`~lhotse.cut.MonoCut`, :class:`~lhotse.cut.MixedCut`, and :class:`~lhotse.cut.PaddingCut` that are described below in more detail:

.. autoclass:: lhotse.cut.MonoCut
    :no-members:
    :no-special-members:
    :noindex:

.. autoclass:: lhotse.cut.MixedCut
    :no-members:
    :no-special-members:
    :noindex:


.. autoclass:: lhotse.cut.PaddingCut
    :no-members:
    :no-special-members:
    :noindex:

Audio compression in Shar
*************************

Shar accepts a requested bitrate for each Opus or MP3 audio field. Values are
in bits per second. For example, to request 24 kbps for the main recording::

    from pathlib import Path
    from lhotse import audio_backend

    output_dir = Path("dataset-shar")
    output_dir.mkdir(parents=True, exist_ok=True)
    with audio_backend("TorchcodecBackend"):
        cuts.to_shar(
            output_dir,
            fields={"recording": "opus"},
            audio_bitrate={"recording": 24000},
        )

Custom audio fields and ``num_jobs > 1`` are supported. With ``spawn`` workers,
select the backend via ``LHOTSE_AUDIO_BACKEND``; a parent context is not inherited.
Omitted fields keep encoder defaults. Explicit bitrates require TorchCodec with
FFmpeg or TorchAudio's legacy FFmpeg backend. Other built-in backends reject them;
the default composite backend tries another available backend.

Bitrates are requests, not fixed file sizes: encoders may use VBR or round to
supported values. Explicit Opus export uses 48 kHz where the encoder requires it,
including when TorchAudio is absent.

To compare storage, export time and cached reads on a local subset::

    python examples/benchmark_shar_audio_bitrate.py \
        --cuts cuts.jsonl.gz --output-dir benchmark --num-cuts 100 --repeats 3

Use a new output directory. The report records wall/CPU time and versions; reads
include decoding, resampling to the input rate and shape/finiteness checks.
It does not measure network storage, GPU utilization or model accuracy.

CLI
***

We provide a limited CLI to manipulate Lhotse manifests.
Some examples of how to perform manipulations in the terminal:

.. code-block:: bash

    # Reject short segments
    lhotse filter 'duration>=3.0' cuts.jsonl cuts-3s.jsonl
    # Pad short segments to 5 seconds.
    lhotse cut pad --duration 5.0 cuts-3s.jsonl cuts-5s-pad.jsonl
    # Truncate longer segments to 5 seconds.
    lhotse cut truncate --max-duration 5.0 --offset-type random cuts-5s-pad.jsonl cuts-5s.jsonl
