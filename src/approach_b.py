"""
Approach B: Fact-Based Validation.
"""

import itertools
import sys
import spacy
from sentence_transformers import SentenceTransformer, util


class ApproachB:
    """
    Implements Fact-Based Validation (Approach B).
    Extracts entities and SVO triples to compare the summary against the source document.
    Includes detailed JSON error reporting.
    """

    def __init__(self, ner_model_name, embedding_model_name, similarity_threshold=0.8):
        print(
            f"Initializing Approach B with NER model '{ner_model_name}' and embedding model '{embedding_model_name}'"
        )
        try:
            self.nlp = spacy.load(ner_model_name)
            print("spaCy model loaded successfully.")
        except OSError:
            print(f"\n[ERROR] spaCy model '{ner_model_name}' not found.")
            print(
                "Please run 'bash run.sh' again. The setup script will download the required model."
            )
            sys.exit(1)

        try:
            self.embedding_model = SentenceTransformer(embedding_model_name)
            print("SentenceTransformer model loaded successfully.")
        except Exception as e:
            print(
                f"\n[ERROR] Could not load SentenceTransformer model '{embedding_model_name}'."
            )
            print(f"Underlying error: {e}")
            sys.exit(1)

        self.similarity_threshold = similarity_threshold

    def _extract_entities(self, text):
        doc = self.nlp(text)
        return {ent.text.lower() for ent in doc.ents}

    def _extract_svo_triples(self, text):
        """
        Extracts Subject-Verb-Object (SVO) triples from text.
        the identified components are grammatically correct.
        """
        doc = self.nlp(text)
        triples = []
        for sent in doc.sents:
            # Use both dependency and POS tags for more accurate extraction
            subjects = [
                tok
                for tok in sent
                if "subj" in tok.dep_ and tok.pos_ in ("NOUN", "PROPN", "PRON")
            ]
            verbs = [tok for tok in sent if tok.pos_ == "VERB"]
            objects = [
                tok
                for tok in sent
                if "obj" in tok.dep_ and tok.pos_ in ("NOUN", "PROPN", "PRON")
            ]

            # If we have at least one of each, form the triples
            if subjects and verbs and objects:
                for s, v, o in itertools.product(subjects, verbs, objects):
                    triples.append((s.text, v.lemma_, o.text))
        return set(triples)

    def calculate_score(self, document, summary, return_report=False):
        """
        Calculates the final score for Approach B and optionally returns a detailed error report.
        """
        summary_entities = self._extract_entities(summary)
        summary_triples = self._extract_svo_triples(summary)

        doc_entities = self._extract_entities(document)
        doc_triples = self._extract_svo_triples(document)

        # --- Entity Precision and Hallucination Report ---
        unsupported_entities = summary_entities - doc_entities
        if not summary_entities:
            entity_precision = 1.0
        else:
            entity_precision = len(summary_entities.intersection(doc_entities)) / len(
                summary_entities
            )

        # --- Triple Precision and Unsupported Report ---
        unsupported_triples_report = []
        if not summary_triples:
            triple_precision = 1.0
        else:
            supported_triples_count = 0
            summary_triple_list = list(summary_triples)

            if not doc_triples:
                triple_precision = 0.0
                for s_triple in summary_triple_list:
                    unsupported_triples_report.append(
                        {
                            "triple": f"({s_triple[0]}, {s_triple[1]}, {s_triple[2]})",
                            "status": "Unsupported",
                        }
                    )
            else:
                doc_triple_list = list(doc_triples)
                summary_verbs = [t[1] for t in summary_triple_list]
                doc_verbs = [t[1] for t in doc_triple_list]

                verb_embeddings_summary = self.embedding_model.encode(
                    summary_verbs, convert_to_tensor=True
                )
                verb_embeddings_doc = self.embedding_model.encode(
                    doc_verbs, convert_to_tensor=True
                )

                cosine_scores = util.pytorch_cos_sim(
                    verb_embeddings_summary, verb_embeddings_doc
                )

                for i, s_triple in enumerate(summary_triple_list):
                    s_subj, s_verb, s_obj = s_triple
                    is_supported = False
                    for j, d_triple in enumerate(doc_triple_list):
                        d_subj, _, d_obj = d_triple
                        if (
                            s_subj.lower() in d_subj.lower()
                            or s_obj.lower() in d_obj.lower()
                        ):
                            if cosine_scores[i][j] > self.similarity_threshold:
                                is_supported = True
                                break
                    if is_supported:
                        supported_triples_count += 1
                    else:
                        unsupported_triples_report.append(
                            {
                                "triple": f"({s_subj}, {s_verb}, {s_obj})",
                                "status": "Unsupported",
                            }
                        )

                triple_precision = supported_triples_count / len(summary_triples)

        # --- Final Score and Report ---
        final_score = 0.6 * entity_precision + 0.4 * triple_precision

        if return_report:
            report = {
                "entity_hallucinations": list(unsupported_entities),
                "unsupported_triples": unsupported_triples_report,
            }
            return final_score, report
        else:
            return final_score
