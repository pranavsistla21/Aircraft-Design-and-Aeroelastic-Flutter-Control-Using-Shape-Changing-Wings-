"""Main menu for the rectangular metamaterial plate project.

Run this file. You do not need to run the other top-level files directly.
"""

from plate_model import PlateSettings
from analysis import design_comparison, validate_model, subsonic_sweep


def main():
    settings = PlateSettings()

    while True:
        print("\n" + "=" * 52)
        print(" RECTANGULAR METAMATERIAL PLATE")
        print("=" * 52)
        print("1. Compare plate designs")
        print("2. Check the model and convergence")
        print("3. Run the optional subsonic airflow study")
        print("4. Show / edit the main settings")
        print("0. Exit")

        choice = input("\nChoose an option: ").strip()

        try:
            if choice == "1":
                design_comparison(settings)
            elif choice == "2":
                validate_model(settings)
            elif choice == "3":
                speed_text = input("Maximum airflow speed in m/s [80]: ").strip()
                max_speed = float(speed_text) if speed_text else 80.0
                subsonic_sweep(settings, max_speed=max_speed)
            elif choice == "4":
                print("\nCurrent rectangular plate settings")
                for key, value in vars(settings).items():
                    print("  {}: {}".format(key, value))
                print("\nTo change these, edit the defaults in plate_model.py.")
            elif choice == "0":
                print("Finished.")
                break
            else:
                print("Please choose 0, 1, 2, 3 or 4.")
        except Exception as error:
            print("\nThat run stopped because of an error:")
            print("{}: {}".format(type(error).__name__, error))
            print("Check the settings and the README before trying again.")


if __name__ == "__main__":
    main()
