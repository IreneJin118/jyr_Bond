-- Run against a fresh DuckDB file. The films and reviews are fictional.
BEGIN TRANSACTION;

CREATE TABLE movies (
    movie_id VARCHAR PRIMARY KEY,
    movie_title VARCHAR NOT NULL,
    movie_info VARCHAR NOT NULL,
    genres VARCHAR NOT NULL
);

CREATE TABLE critic_reviews (
    row_id VARCHAR PRIMARY KEY,
    movie_id VARCHAR NOT NULL REFERENCES movies (movie_id),
    review_content VARCHAR NOT NULL,
    label VARCHAR NOT NULL CHECK (label IN ('Fresh', 'Rotten')),
    enabled BOOLEAN NOT NULL
);

INSERT INTO movies VALUES
    ('m01', 'Lanterns Over Bracken Bay', 'A lighthouse keeper helps a fishing village through a winter storm.', 'Drama'),
    ('m02', 'Clockwork Couriers', 'Two bicycle messengers race across a city full of mechanical wonders.', 'Adventure'),
    ('m03', 'Paper Moons of Juniper Hill', 'A young artist prepares an exhibit with help from her family.', 'Comedy');

INSERT INTO critic_reviews VALUES
    ('r01', 'm01', 'I loved this wonderful film. The performances are excellent and the ending is deeply moving.', 'Fresh', TRUE),
    ('r02', 'm02', 'I hated this movie. The story is dull, the acting is awful, and I cannot recommend it.', 'Rotten', TRUE),
    ('r03', 'm03', 'A delightful comedy with charming characters. I laughed throughout and would happily watch it again.', 'Fresh', TRUE),
    ('r04', 'm01', 'A tedious film with no emotional impact. I wish I had skipped it.', 'Rotten', FALSE),
    ('r05', 'm01', 'The film is painfully slow and the dialogue is terrible. I disliked it from beginning to end.', 'Rotten', TRUE),
    ('r06', 'm02', 'A thrilling, beautifully staged adventure. I loved the lively performances and recommend it highly.', 'Fresh', TRUE),
    ('r07', 'm03', 'None of the jokes land. The story is irritating and the movie is a complete waste of time.', 'Rotten', TRUE),
    ('r08', 'm01', 'An excellent drama. The cast is outstanding and the story kept me engaged until the final scene.', 'Fresh', TRUE),
    ('r09', 'm03', 'A warm and funny film that deserves an enthusiastic recommendation.', 'Fresh', FALSE),
    ('r10', 'm02', 'The action is confusing and the characters are boring. This is a disappointing film.', 'Rotten', TRUE),
    ('r11', 'm03', 'I thoroughly enjoyed this charming film. The jokes are sharp and the ending is lovely.', 'Fresh', TRUE),
    ('r12', 'm02', 'A fantastic film with inventive action and a joyful story. I highly recommend it.', 'Fresh', TRUE);

COMMIT;
