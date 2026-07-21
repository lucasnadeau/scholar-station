from datetime import date
from dateutil.relativedelta import relativedelta
from dotenv import load_dotenv
load_dotenv()

import os
from newsapi import NewsApiClient
newsapi = NewsApiClient(api_key=os.getenv("NEWS_API_KEY"))

today = date.today()
one_month_ago = today - relativedelta(months=1)

query = "quantum computing"
results = newsapi.get_everything(q=query,
                                    from_param=str(one_month_ago),
                                    to=str(today),
                                    language='en',
                                    sort_by='relevancy',
                                    page_size = 1,
                                    page=1)

articles = results['articles']
article = articles[0]
print(article['content'])