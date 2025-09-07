from selenium import webdriver
from selenium.webdriver.common.by import By
import time

# URL of the YouTube search results page
url = "https://www.youtube.com/results?search_query=politics+english&sp=EgIYAQ%253D%253D"

driver = webdriver.Chrome()  # chromedriver

driver.get(url)

time.sleep(5)

for _ in range(3):
    driver.execute_script("window.scrollTo(0, document.documentElement.scrollHeight);")
    time.sleep(2)

video_elements = driver.find_elements(By.CSS_SELECTOR, 'a#video-title')
video_links = [element.get_attribute('href') for element in video_elements if element.get_attribute('href')]

driver.quit()

with open('../youtube_video_links.txt', 'w') as file:
    for link in video_links:
        file.write(link + '\n')

print(f"Extracted {len(video_links)} video links and saved to youtube_video_links.txt")