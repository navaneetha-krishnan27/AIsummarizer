-- 1. Create the Database
CREATE DATABASE IF NOT EXISTS nlp_summarizer;
USE nlp_summarizer;

-- 2. Create the User Table
CREATE TABLE IF NOT EXISTS user (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(150) NOT NULL UNIQUE,
    password VARCHAR(150) NOT NULL
);

-- 3. Create the Summary Table
CREATE TABLE IF NOT EXISTS summary (
    id INT AUTO_INCREMENT PRIMARY KEY,
    filename VARCHAR(150),
    original_text LONGTEXT,  -- LONGTEXT used to store large documents (100+ pages)
    summary_text LONGTEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    user_id INT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES user(id) ON DELETE CASCADE
);

-- Optional: Verify tables were created
SHOW TABLES;
-- 2. Add the missing 'language' column to the 'summary' table
-- This fixes the "Unknown column 'language'" error.
ALTER TABLE summary 
ADD COLUMN language VARCHAR(10) DEFAULT 'en';

-- 3. (Optional) If you plan to summarize VERY large files (100+ pages),
-- modify the text columns to hold more data (LONGTEXT holds up to 4GB).
ALTER TABLE summary 
MODIFY COLUMN original_text LONGTEXT;

ALTER TABLE summary 
MODIFY COLUMN summary_text LONGTEXT;

-- 4. Verify the change (This will show you the new table structure)
DESCRIBE summary;
USE nlp_summarizer;

CREATE TABLE chat_message (
    id INT AUTO_INCREMENT PRIMARY KEY,
    summary_id INT NOT NULL,
    user_id INT NOT NULL,
    message TEXT NOT NULL,
    sender VARCHAR(10) NOT NULL, -- 'user' or 'bot'
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (summary_id) REFERENCES summary(id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES user(id) ON DELETE CASCADE
);
USE nlp_summarizer;

-- Add new columns
ALTER TABLE user ADD COLUMN email VARCHAR(150) UNIQUE;
ALTER TABLE user ADD COLUMN dob DATE;
ALTER TABLE user ADD COLUMN auth_provider VARCHAR(50) DEFAULT 'local';

-- Make password optional (for Social Login users)
ALTER TABLE user MODIFY COLUMN password VARCHAR(150) NULL;
DELETE FROM user WHERE username = 'navanee';
