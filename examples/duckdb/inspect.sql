-- Input relation before the SQL predicate.
SELECT row_id, movie_id, label, enabled
FROM critic_reviews
ORDER BY row_id;

-- Candidate rows after SQL joins and applies the enabled predicate.
SELECT *
FROM bond_query_input
ORDER BY "position";

-- Model output for each candidate, including the raw generated text.
SELECT *
FROM bond_predictions
ORDER BY "position";

-- Final SQL result, filtered using the model prediction.
SELECT *
FROM bond_matches
ORDER BY "position";
