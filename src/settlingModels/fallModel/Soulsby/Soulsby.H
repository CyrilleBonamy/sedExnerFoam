/*---------------------------------------------------------------------------*\
Copyright (C) 2022 Matthias Renaud, Cyrille Bonamy, Julien Chauchat
                   and contributors

License
    This file is part of sedExnerFoam.

    sedExnerFoam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    sedExnerFoam is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with sedExnerFoam.  If not, see <http://www.gnu.org/licenses/>.

Description
    Soulsby (1997):
        Ufall0 = nu/dS (sqrt(10.36^2 + 1.049 Dstar^3) - 10.36)

\*---------------------------------------------------------------------------*/
#ifndef SoulsbyFall_H
#define SoulsbyFall_H

#include "fallModel.H"

namespace Foam
{
namespace settlingModels
{

class Soulsby
:
    public fallModel
{

    protected:

    // Protected member functions

    //- Get settling velocity of a lone particle in a fluid
    dimensionedScalar Ufall0
    (
        const dimensionedScalar& dS,
        const dimensionedScalar& rhoS,
        const dimensionedScalar& rhoF,
        const dimensionedScalar& nuF,
        const dimensionedScalar& g
    ) const;


public:

    //- Runtime type information
    TypeName("Soulsby");


    // Constructors

    //- Construct from components
    Soulsby(const dictionary& dict);


    //- Destructor
    virtual ~Soulsby();

};

} // End namespace settlingModels
} // End namespace Foam

#endif
