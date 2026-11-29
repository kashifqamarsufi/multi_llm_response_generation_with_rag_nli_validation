"""
Number Validator

Extracts numerical values from the generated response
and retrieved context and compares them.
"""

import re


class NumberValidator:

    def __init__(self):
        pass

    # --------------------------------------------------

    def extract_numbers(self, text):

        pattern = r"""
            \$?\d+(?:,\d{3})*(?:\.\d+)?%?
        """

        matches = re.findall(
            pattern,
            text,
            flags=re.VERBOSE
        )

        numbers = []

        seen = set()

        for number in matches:

            value = number.replace(",", "")

            if value in seen:
                continue

            seen.add(value)

            numbers.append(value)

        return numbers

    # --------------------------------------------------

    def compare(
        self,
        response,
        context
    ):

        response_numbers = self.extract_numbers(response)

        context_numbers = self.extract_numbers(context)

        response_set = set(response_numbers)

        context_set = set(context_numbers)

        matched = sorted(
            response_set & context_set
        )

        missing = sorted(
            response_set - context_set
        )

        extra = sorted(
            context_set - response_set
        )

        if len(response_set | context_set) == 0:

            similarity = 1.0

        else:

            similarity = (

                len(matched)

                /

                len(response_set | context_set)

            )

        return {

            "number_similarity": similarity,

            "matched_numbers": matched,

            "missing_numbers": missing,

            "extra_numbers": extra,

            "response_numbers": response_numbers,

            "context_numbers": context_numbers

        }