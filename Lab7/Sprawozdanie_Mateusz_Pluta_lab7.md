# Szablon sprawozdania laboratoryjnego

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy
**Zajęcia nr / temat:** 7 / Projekt generacyjny cz. 2 – budowa i uczenie Char-RNN
**Autor / grupa:** Mateusz Pluta / GL 5.03
**Data:** 03.12.2026r.

## 1. Cel ćwiczenia

Zbudowanie i wytrenowanie modelu Char-RNN (Embedding → GRU/LSTM → warstwa liniowa), który przewiduje następny znak w korpusie z lab. 6. Porównanie dwóch wariantów w krótkim pilotażu, dłuższy trening wybranego z walidacją, zapis checkpointu best i ocena na zbiorze testowym.

## 2. Metoda i implementacja

- **Narzędzia:** Python, PyTorch (nn.Embedding, nn.GRU, nn.LSTM, nn.Linear), Adam, CrossEntropyLoss, Matplotlib.
- **Notatnik:** https://github.com/mattty1/Speech-Recognition.git
- **Dane:** *Lalka* tom I, ten sam podział 80/10/10 i słownik znaków z lab. 6 (V = 101). Użyto SEKW = 40, bo na lab. 6 długość okna prawie nie zmieniała liczby par, a 40 znaków daje wystarczający kontekst przy małym koszcie. Okna treningowe mają krok 1, a walidacyjne i testowe są rozłączne (krok = 40), żeby każdy znak oceniać raz.
- **Konfiguracja:** batch_size = 64, Adam z lr = 3e-3, clipping gradientu 5.0, emb = 32, hidden = 128, ziarno = 0, urządzenie: CPU. Teacher forcing, stan ukryty zerowany w każdym oknie. Strata to średnia entropia krzyżowa po wszystkich pozycjach (z ważeniem krótszego batcha), PPL = exp(strata). W walidacji model.eval() i torch.no_grad().

## 3. Wyniki

**Pilotaż.** Porównano GRU i LSTM, oba z jedną warstwą. Zmierzono czas kroku (GRU: 47.7 ms, LSTM: 61.5 ms) i na tej podstawie ustalono wspólny limit 900 aktualizacji z walidacją po 450 i 900 krokach. Oba warianty dostały te same batche w tej samej kolejności (osobny generator z tym samym ziarnem).

| Wariant | Parametry | Val PPL (450 kroków) | Val PPL (900 kroków) | Czas treningu |
|---|---|---|---|---|
| GRU (1 warstwa) | 78 469 | 6.985 | 5.934 | 49.1 s |
| LSTM (1 warstwa) | 99 205 | 8.187 | 6.875 | 53.5 s |

Do dalszego treningu wybrano GRU, bo w obu momentach ma niższą PPL, ma mniej parametrów i trenuje się krócej.

**Trening i test.** Budżet: 12 500 aktualizacji (ok. 10 minut), walidacja co 400 kroków, czas treningu 655.5 s. Checkpoint best pochodzi z kroku 12000 (strata val = 1.5903, PPL val = 4.905, strata train w tym punkcie = 1.5316).

![alt text](Strata-uczenia-i-walidacji.png)

| Zbiór | Strata | PPL |
|---|---|---|
| Walidacja (best) | 1.5903 | 4.905 |
| Test (best) | 1.6457 | 5.185 |

**Sprawdzenie checkpointu.** Model odtworzono z zapisanej konfiguracji (typ = GRU, layers = 1, emb = 32, hidden = 128, dropout = 0.0) i wczytano z char_rnn_best.pt w osobnej komórce. Generowanie z temperaturą 0.8:

```
Początek    : Wokulski
Kontynuacja : przyjmując go od tego rozmawią z wszystko — miał na którego i Mraczewskiemu, wielki i oczyma ma przed śliwem i cię ich inkaszcie?… Tylko bratują na szybko uznałem kobietami, przedbował wysoka, który m
```

## 4. Analiza i interpretacja

- **Pilotaż:** GRU uczył się szybciej niż LSTM, bo po 900 krokach jego PPL jest niższa o ok. 0.9 (5.934 vs 6.875), a przy 450 krokach o ok. 1.2. LSTM ma ok. 26% więcej parametrów (4 bramki zamiast 3) i jest wolniejszy. Pilotaż trwał krótko i użyto jednego ziarna, więc kolejność wariantów mogłaby się zmienić przy dłuższym treningu.
- **Krzywe:** strata treningowa i walidacyjna spadają razem, a od ok. 2000 kroków strata train jest niższa od val. Po ok. 8000 krokach krzywa val prawie się wypłaszcza (ok. 1.59–1.60) i nie rośnie, więc przeuczenia nie widać. Różnica train–val na końcu jest mała (1.532 vs 1.590). Model jest raczej ograniczony małym rozmiarem (hidden = 128) i krótkim budżetem niż przeuczony. Najniższa strata val (krok 12000) jest tylko minimalnie lepsza od sąsiednich punktów (np. 1.591 w kroku 12400). Strata train jest uśredniana w trakcie uczenia (wagi się zmieniają), więc nie jest w pełni porównywalna ze stratą val.
- **PPL:** test (5.185) jest nieco gorszy niż walidacja (4.905). Test to ostatni fragment książki, który może się trochę różnić od reszty, a checkpoint wybrano właśnie po walidacji, więc jej wynik jest lekko optymistyczny. PPL ok. 5 oznacza, że model jest średnio tak niepewny, jakby wybierał spośród ok. 5 znaków (przy V = 101).
- **Próbka:** tekst ma polską pisownię, interpunkcję, myślnik dialogowy i imię bohatera (Mraczewski), ale zdania nie mają sensu i pojawiają się wymyślone formy (np. inkaszcie, przedbował). To typowe dla małego modelu znakowego.
- **Ograniczenia:** krótki budżet treningu, jedna książka jednego autora, tylko dwa warianty i jedno ziarno.

## 5. Wnioski

- Wytrenowano Char-RNN na *Lalce* i zapisano checkpoint best razem z wagami, konfiguracją i słownikiem. Wczytanie go w osobnej komórce pozwoliło wygenerować tekst, więc jest gotowy na lab. 8.
- W pilotażu lepiej wypadł GRU (niższa PPL, mniej parametrów, krótszy czas), a końcowy wynik na teście to PPL 5.185.
- Model nie jest przeuczony, więc można go jeszcze poprawić: dłuższy trening, większe hidden lub dwie warstwy (z dropoutem), harmonogram lr oraz kilka ziaren dla pewniejszego porównania wariantów.

---

## Kryteria oceny (rubryka)

| Element | Waga |
|---|---|
| Poprawność implementacji | 40% |
| Wyniki i ich interpretacja | 30% |
| Czytelność kodu (PEP8, komentarze) | 20% |
| Wnioski | 10% |

Próg zaliczenia sprawozdań (O1): 90%. Oddanie: do tygodnia po zajęciach.

---

Prowadzący: dr Tomasz Cieplak / mgr inż. Patryk Marek, Rok akademicki: 2026/27
