import pytest
from datasets import Dataset
from PIL import Image

from docagent_kv.evaluation import examples


def make_row(question_id, num_pages, answer_page):
    """Each page has its own width, which identifies it in the assertions."""
    images = {
        f"image_{index}": Image.new("L", (index, 5)) if index <= num_pages else None
        for index in range(1, 21)
    }
    return {
        "questionId": question_id,
        "question": "Which value?",
        "page_ids": str([f"doc_p{index}" for index in range(num_pages)]),
        "answers": "['0.28', \"l'autre\"]",
        "answer_page_idx": str(answer_page),
        **images,
    }


def test_mp_docvqa_page_modes():
    row = make_row("1", num_pages=4, answer_page=2)

    everything = examples.from_mp_docvqa(row, "all")
    oracle = examples.from_mp_docvqa(row, "oracle")

    assert [image.width for image in everything.images] == [1, 2, 3, 4]
    assert [image.width for image in oracle.images] == [3]
    assert oracle.images[0].mode == "RGB"
    assert everything.answers == ["0.28", "l'autre"]
    for example in (everything, oracle):
        assert (example.num_pages, example.answer_page) == (4, 2)


def test_mp_docvqa_rejects_page_out_of_range():
    with pytest.raises(ValueError, match="page 4 out of 4"):
        examples.from_mp_docvqa(make_row("1", 4, 4), "oracle")


def test_parse_text_list_rejects_other_values():
    with pytest.raises(ValueError, match="Expected a list"):
        examples.parse_text_list("'0.28'")


@pytest.mark.parametrize(
    ("convert", "types_column"),
    [
        (examples.from_docvqa, "question_types"),
        (examples.from_infographicvqa, "answer_type"),
    ],
)
def test_single_page_datasets(convert, types_column):
    row = {
        "questionId": "7",
        "question": "Which value?",
        "answers": ["0.28"],
        types_column: ["layout"],
        "image": Image.new("L", (5, 5)),
    }
    example = convert(row, "all")
    assert example.images[0].mode == "RGB"
    assert example.question_types == ["layout"]
    assert (example.num_pages, example.answer_page) == (1, 0)


def test_load_examples_draws_the_same_questions_in_both_modes(monkeypatch):
    lengths = [1, 2, 3, 4, 5, 6, 7, 8]
    dataset = Dataset.from_list(
        [make_row(str(length), length, length - 1) for length in lengths]
    )
    spec = examples.DatasetSpec(lambda split: dataset, "val", examples.from_mp_docvqa)
    monkeypatch.setitem(examples.DATASETS, "mp_docvqa", spec)

    everything = list(examples.load_examples("mp_docvqa", "all", 4, max_pages=6))
    oracle = list(examples.load_examples("mp_docvqa", "oracle", 4, max_pages=6))

    ids = [example.question_id for example in everything]
    assert ids == [example.question_id for example in oracle]
    assert len(ids) == 4
    assert all(example.num_pages <= 6 for example in everything)
    assert all(len(example.images) == 1 for example in oracle)


def test_load_examples_rejects_unknown_mode():
    with pytest.raises(ValueError, match="page mode"):
        examples.load_examples("mp_docvqa", "first")
